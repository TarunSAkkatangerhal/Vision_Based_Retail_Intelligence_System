"""Compare production detector settings with independently counted shelf regions."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np
import torch

from shared.config import FRAME_PROCESS_HEIGHT, FRAME_PROCESS_WIDTH, MODEL_PATHS, PRODUCT_INFER_SIZE
from vision.inventory import scale_regions, shelf_at
from vision.product_detection import detect_products


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_session(path):
    session = json.loads(path.read_text(encoding="utf-8-sig"))
    video = path.parent / session["video"]
    if file_hash(video) != session["video_sha256"].lower():
        raise ValueError("Video checksum differs from the labeled recording.")
    config = json.loads((path.parent / session["calibration"]).read_text(encoding="utf-8-sig"))
    w, h = config["frame_width"], config["frame_height"]
    names = set()
    for shelf in config["shelves"]:
        name = shelf["name"]
        if not name or name == "shelf_unknown" or name in names:
            raise ValueError(f"Invalid or repeated shelf name {name!r}")
        if not (0 <= shelf["x_min"] < shelf["x_max"] <= w and 0 <= shelf["y_min"] < shelf["y_max"] <= h):
            raise ValueError(f"Invalid bounds for {name}")
        names.add(name)
    indices = set()
    for frame in session["frames"]:
        idx, counts = frame["index"], frame["counts"]
        if type(idx) is not int or idx < 0 or idx in indices:
            raise ValueError("Expected unique, nonnegative frame indices.")
        if not counts or counts.keys() - names or any(type(n) is not int or n < 0 for n in counts.values()):
            raise ValueError(f"Invalid shelf labels on frame {idx}")
        indices.add(idx)
    if not indices:
        raise ValueError("At least one labeled frame is required.")
    return video, config, session


def read_frame(cap, index):
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
        raise ValueError(f"Could not seek to frame {index}")
    ok, image = cap.read()
    if not ok:
        raise ValueError(f"Could not decode frame {index}")
    if min(FRAME_PROCESS_WIDTH, FRAME_PROCESS_HEIGHT) > 0:
        image = cv2.resize(image, (FRAME_PROCESS_WIDTH, FRAME_PROCESS_HEIGHT), interpolation=cv2.INTER_AREA)
    return image


def score(observations):
    errors = [abs(row["expected"] - row["detected"]) for row in observations]
    empty = [row for row in observations if row["expected"] == 0]
    predicted_empty = [row for row in observations if row["detected"] == 0]
    true_empty = sum(row["detected"] == 0 for row in empty)
    return dict(count_mae=sum(errors) / len(errors), exact_counts=errors.count(0),
                shelf_observations=len(errors), actual_empty=len(empty),
                false_empty=len(predicted_empty)-true_empty,
                stockout_precision=true_empty / len(predicted_empty) if predicted_empty else None,
                stockout_recall=true_empty / len(empty) if empty else None)


def evaluate(cap, config, labels, threshold, tiling):
    options = dict(confidence=threshold, tiling=tiling)
    # Warm the actual inference path once. File seeking, decoding and shelf assignment
    # are outside the timed interval for every configuration.
    detect_products(read_frame(cap, labels[0]["index"]), **options)
    observations, timings = [], []
    for label in labels:
        frame = read_frame(cap, label["index"])
        h, w = frame.shape[:2]
        regions = scale_regions(config["shelves"], config["frame_width"], config["frame_height"], w, h)
        start = perf_counter()
        detections = detect_products(frame, **options)
        timings.append((perf_counter() - start) * 1000)
        counts = Counter()
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            counts[shelf_at((x1+x2)/2, (y1+y2)/2, regions)] += 1
        for shelf, expected in label["counts"].items():
            observations.append(dict(frame=label["index"], shelf=shelf, expected=expected, detected=counts[shelf]))
    return dict(confidence=threshold, tiling=tiling, **score(observations),
                median_detector_ms=round(float(np.median(timings)), 1),
                p95_detector_ms=round(float(np.percentile(timings, 95)), 1),
                observations=observations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--confidence", nargs="+", type=float, default=[0.25, 0.35])
    parser.add_argument("--tiling", choices=["off", "on", "both"], default="off")
    parser.add_argument("--output", type=Path, help="Save settings, metrics and per-shelf counts as JSON")
    args = parser.parse_args()
    if any(not 0 < c <= 1 for c in args.confidence):
        parser.error("Confidence thresholds must be in (0, 1].")
    model = Path(MODEL_PATHS["inventory"])
    if not model.is_file():
        parser.error(f"Expected local inventory weights at {model}")
    video, config, session = load_session(args.session)
    modes = [False, True] if args.tiling == "both" else [args.tiling == "on"]
    runs = []
    cap = cv2.VideoCapture(str(video))
    try:
        for tiling in modes:
            for threshold in args.confidence:
                run = evaluate(cap, config, session["frames"], threshold, tiling)
                runs.append(run)
                print(f"conf={threshold:g} tiled={tiling} MAE={run['count_mae']:.2f} "
                      f"false_empty={run['false_empty']} median_ms={run['median_detector_ms']}", flush=True)
    finally:
        cap.release()
    if args.output:
        report = dict(session=args.session.name, session_sha256=file_hash(args.session),
                      calibration_sha256=file_hash(args.session.parent / session["calibration"]),
                      video_sha256=session["video_sha256"], weights=str(model), weights_sha256=file_hash(model),
                      device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
                      torch_version=str(torch.__version__), infer_size=PRODUCT_INFER_SIZE,
                      processing_size=[FRAME_PROCESS_WIDTH, FRAME_PROCESS_HEIGHT], runs=runs)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

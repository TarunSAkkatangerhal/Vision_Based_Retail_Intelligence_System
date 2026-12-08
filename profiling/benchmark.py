"""Measure product detection on evenly spaced frames of a local video."""

import argparse
from time import perf_counter

import cv2
import numpy as np

from shared.config import FRAME_PROCESS_WIDTH, FRAME_PROCESS_HEIGHT, MODEL_PATHS
from vision.product_detection import detect_products


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    cap = cv2.VideoCapture(args.video)
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or count < 1:
            parser.error("expected a readable video with a known frame count")
        indices = np.linspace(0, count - 1, min(count, args.samples), dtype=int)
        times = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Could not decode frame {index}")
            if min(FRAME_PROCESS_WIDTH, FRAME_PROCESS_HEIGHT) > 0:
                frame = cv2.resize(frame, (FRAME_PROCESS_WIDTH, FRAME_PROCESS_HEIGHT),
                                   interpolation=cv2.INTER_AREA)
            start = perf_counter()
            boxes = detect_products(frame)
            elapsed = 1000 * (perf_counter() - start)
            times.append(elapsed)
            print(f"frame={index} detections={len(boxes)} detector_ms={elapsed:.1f}")
        print(f"model={MODEL_PATHS['inventory']} first_call_ms={times[0]:.1f}")
        if len(times) > 1:
            median, p95 = np.percentile(times[1:], [50, 95])
            print(f"warm_samples={len(times)-1} median_ms={median:.1f} p95_ms={p95:.1f}")
    finally:
        cap.release()


if __name__ == "__main__":
    main()

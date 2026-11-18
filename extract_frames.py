#!/usr/bin/env python3
"""Extract one frame at a fixed time interval from a video."""

import argparse
from pathlib import Path

import cv2

from vision.product_detection import detect_products
from vision.skeleton_tracking import _extract_persons_from_pose, draw_skeleton


def annotate_frame(frame):
    """Run product and pose detection and draw their annotations."""
    detections = detect_products(frame)
    annotated = frame.copy()

    for detection in detections:
        x1, y1, x2, y2 = [int(value) for value in detection["bbox"]]
        label = f'{detection["product_name"]} {detection["confidence"]:.0%}'
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        cv2.rectangle(
            annotated,
            (x1, max(0, y1 - text_height - 6)),
            (x1 + text_width, y1),
            (0, 255, 0),
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1, max(text_height, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
        )

    persons = _extract_persons_from_pose(frame)
    draw_skeleton(annotated, persons)

    return annotated, len(detections), len(persons)


def extract_frames(video_path: str, output_dir: str, interval_seconds: float) -> int:
    """Save frames from video_path every interval_seconds and return the count."""
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be greater than zero")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        capture.release()
        raise RuntimeError("Could not determine the video's frame rate")

    next_capture_time = 0.0
    saved_count = 0
    frame_number = 0

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            timestamp = frame_number / fps
            if timestamp + (1 / fps) >= next_capture_time:
                output_file = output_path / f"frame_{timestamp:09.2f}s.jpg"
                annotated_frame, detection_count, person_count = annotate_frame(frame)
                if not cv2.imwrite(str(output_file), annotated_frame):
                    raise RuntimeError(f"Could not save frame: {output_file}")
                print(
                    f"Saved {output_file} at {timestamp:.2f}s "
                    f"({detection_count} products, {person_count} people)"
                )
                saved_count += 1
                next_capture_time += interval_seconds

            frame_number += 1
    finally:
        capture.release()

    return saved_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract one frame every N seconds from a video."
    )
    parser.add_argument("video", help="Path to the input video")
    parser.add_argument(
        "output_dir",
        nargs="?",
        default="extracted_frames",
        help="Folder for extracted images (default: extracted_frames)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=60.0,
        help="Seconds between frames (default: 60)",
    )
    args = parser.parse_args()

    try:
        count = extract_frames(args.video, args.output_dir, args.interval)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))

    print(f"Extracted {count} frame(s) into {args.output_dir}")


if __name__ == "__main__":
    main()

import logging
import sys
import time
from pathlib import Path
from typing import Generator

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def get_frame_generator(source: str) -> Generator[np.ndarray, None, None]:
    """
    Yield frames one at a time from an MP4 file, RTSP stream, or webcam.

    Args:
        source: Path to an MP4 file, an RTSP stream URL, or a digit for webcam index.

    Yields:
        numpy.ndarray: A single video frame (BGR format).
    """
    logger.info("Opening video source: %s", source)
    # If source is a digit string like "0", treat it as a webcam index
    for frame, _ in timed_frames(source):
        yield frame


def timed_frames(source: str):
    """Yield frames with media time for files and monotonic time for live inputs."""
    if source.isdigit():
        cam_index = int(source)
        # Use DirectShow on Windows for better webcam compatibility
        if sys.platform == "win32":
            cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(cam_index)
    elif Path(source).is_file() and Path(source).suffix.lower() in {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
    }:
        image = cv2.imread(source)
        if image is None:
            logger.error("Failed to read image source: %s", source)
            return
        yield image, 0.0
        logger.info("Image source processed: %s", source)
        return
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        logger.error("Failed to open video source: %s", source)
        return

    is_file = not source.isdigit() and "://" not in source and Path(source).is_file()
    fps = cap.get(cv2.CAP_PROP_FPS)
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if is_file:
                seconds = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if seconds <= 0 and fps > 0:
                    seconds = index / fps
            else:
                seconds = time.monotonic()
            yield frame, seconds
            index += 1
    finally:
        cap.release()

def playback_samples(source, render, stop, stride, limit=None):
    """Present decoded frames on the source clock and keep only the newest inference sample."""
    from threading import Condition, Event, Thread

    if stop is None:
        stop = Event()
    frames = timed_frames(source)
    first = next(frames, None)
    if first is None:
        return
    try:
        # Warm both detectors before starting the playback clock.
        yield 0, first
        if stop.is_set():
            return
        render(0, first[0])
        condition = Condition()
        latest = None
        finished = False
        errors = []

        def play():
            nonlocal latest, finished
            start = time.monotonic()
            is_file = Path(source).is_file()
            try:
                for index, (frame, timestamp) in enumerate(frames, 1):
                    if stop.is_set() or (limit is not None and index >= limit):
                        break
                    if is_file and stop.wait(max(0, start + timestamp - first[1] - time.monotonic())):
                        break
                    render(index, frame)
                    if index % stride == 0:
                        with condition:
                            latest = index, (frame, timestamp)
                            condition.notify()
            except Exception as exc:
                errors.append(exc)
            finally:
                with condition:
                    finished = True
                    condition.notify_all()

        thread = Thread(target=play, daemon=True)
        thread.start()
        try:
            while True:
                with condition:
                    condition.wait_for(lambda: latest is not None or finished)
                    if finished:
                        break
                    sample, latest = latest, None
                yield sample
            if errors:
                raise errors[0]
        finally:
            if not finished:
                stop.set()
            thread.join()
    finally:
        frames.close()

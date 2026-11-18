#!/usr/bin/env python3
"""Run product detection on an image or the first frame of a video."""

import os
import sys
import cv2
from vision.product_detection import detect_products

INPUT_PATH = sys.argv[1] if len(sys.argv) > 1 else "./video/videoplayback.mp4"
OUTPUT_PATH = sys.argv[2] if len(sys.argv) > 2 else "./detection_result.jpg"

def load_image(path):
    """Load an image directly, or fall back to the first video frame."""
    image = cv2.imread(path)
    if image is not None:
        return image

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"ERROR: Could not open image or video: {path}")
        return None
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None

frame = load_image(INPUT_PATH)
if frame is None:
    print(f"ERROR: Could not read input: {INPUT_PATH}")
    exit(1)

print(f"Frame size: {frame.shape}")

# Run detection
print("Running product detection...")
detections = detect_products(frame)

print(f"Detected {len(detections)} products:")
for i, det in enumerate(detections):
    print(f"  {i+1}. {det['product_name']} @ {det['bbox']} conf={det['confidence']:.2f}")

# Draw detections on frame
display = frame.copy()
for det in detections:
    x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
    label = f"{det['product_name']} {det['confidence']:.0%}"
    
    # Draw box
    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # Draw label background
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(display, (x1, y1 - th - 6), (x1 + tw, y1), (0, 255, 0), -1)
    
    # Draw label text
    cv2.putText(display, label, (x1, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

# Save screenshot
cv2.imwrite(OUTPUT_PATH, display)
print(f"\nScreenshot saved to: {OUTPUT_PATH}")

# Also display
print("\nShowing frame (press any key to close)...")
cv2.imshow("Product Detection - First Frame", display)
cv2.waitKey(0)
cv2.destroyAllWindows()

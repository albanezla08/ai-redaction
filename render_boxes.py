"""Render redacted video by drawing filled black boxes over detected regions."""

import argparse
import json
import sys
from pathlib import Path

import cv2


def render_boxes(input_path: Path, boxes_path: Path, output_path: Path) -> None:
    boxes_map: dict[str, list[dict]] = json.loads(boxes_path.read_text())

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"Could not open video: {input_path}", file=sys.stderr)
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    frame_idx = 1  # 1-based to match interpolated_boxes keys
    written = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_boxes = boxes_map.get(str(frame_idx), [])
        for box in frame_boxes:
            x, y, w, h = box["x"], box["y"], box["w"], box["h"]
            # Clamp to frame bounds before drawing
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(width, x + w)
            y2 = min(height, y + h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), thickness=-1)

        out.write(frame)
        written += 1
        frame_idx += 1

        if written % 100 == 0:
            print(f"  Rendered {written}/{total} frames...")

    cap.release()
    out.release()

    # TODO: preserve original audio track by muxing with FFmpeg after rendering
    print(f"Done. Wrote {written} frames to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Render redacted video using interpolated bounding boxes.")
    parser.add_argument("--input", required=True, type=Path, help="Path to original MP4 file")
    parser.add_argument("--boxes", type=Path, default=Path("results/interpolated_boxes.json"),
                        help="Path to interpolated_boxes.json")
    parser.add_argument("--output", type=Path, default=Path("output/redacted.mp4"),
                        help="Path for output MP4 (default: output/redacted.mp4)")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Input video not found: {args.input}", file=sys.stderr)
        sys.exit(1)
    if not args.boxes.exists():
        print(f"Boxes file not found: {args.boxes}", file=sys.stderr)
        sys.exit(1)

    render_boxes(args.input, args.boxes, args.output)


if __name__ == "__main__":
    main()

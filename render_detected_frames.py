"""Render redacted PNGs for each frame that has detections in detections.json."""

import argparse
import json
import sys
from pathlib import Path

import cv2


def render_detected_frames(detections_path: Path, frames_dir: Path, output_dir: Path) -> None:
    detections: list[dict] = json.loads(detections_path.read_text())

    output_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0

    for entry in detections:
        frame_num = entry["frame"]
        boxes = entry["boxes"]

        if not boxes:
            skipped += 1
            continue

        frame_path = frames_dir / f"frame_{frame_num:04d}.png"
        if not frame_path.exists():
            print(f"  Warning: frame file not found: {frame_path}", file=sys.stderr)
            skipped += 1
            continue

        img = cv2.imread(str(frame_path))
        if img is None:
            print(f"  Warning: could not read {frame_path}", file=sys.stderr)
            skipped += 1
            continue

        height, width = img.shape[:2]

        for box in boxes:
            x1 = max(0, box["x"])
            y1 = max(0, box["y"])
            x2 = min(width, box["x"] + box["w"])
            y2 = min(height, box["y"] + box["h"])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), thickness=-1)

        out_path = output_dir / f"frame_{frame_num:04d}.png"
        cv2.imwrite(str(out_path), img)
        print(f"  [{written + 1}] {frame_path.name} -> {out_path.name} ({len(boxes)} box(es))")
        written += 1

    print(f"\nDone. Wrote {written} redacted frame(s) to {output_dir}/ ({skipped} skipped — no detections or missing files).")


def main():
    parser = argparse.ArgumentParser(description="Render redacted PNGs from detections.json and extracted frames.")
    parser.add_argument("--detections", type=Path, default=Path("results/detections.json"),
                        help="Path to detections.json (default: results/detections.json)")
    parser.add_argument("--frames-dir", type=Path, default=Path("frames"),
                        help="Directory containing extracted frame PNGs (default: frames/)")
    parser.add_argument("--output-dir", type=Path, default=Path("redacted_frames"),
                        help="Directory to write redacted PNGs (default: redacted_frames/)")
    args = parser.parse_args()

    if not args.detections.exists():
        print(f"Detections file not found: {args.detections}", file=sys.stderr)
        sys.exit(1)
    if not args.frames_dir.exists():
        print(f"Frames directory not found: {args.frames_dir}", file=sys.stderr)
        sys.exit(1)

    render_detected_frames(args.detections, args.frames_dir, args.output_dir)


if __name__ == "__main__":
    main()

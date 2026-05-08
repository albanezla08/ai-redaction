"""Full video redaction pipeline orchestrator."""

import argparse
import sys
import time
from pathlib import Path

import cv2

from extract_frames import extract_frames
from detect_boxes import detect_boxes
# from interpolate_boxes import interpolate_boxes
from interpolate_boxes_optical_flow import interpolate_boxes_optical_flow as interpolate_boxes
from render_boxes import render_boxes


def get_video_fps(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open video to read FPS: {video_path}", file=sys.stderr)
        sys.exit(1)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, total_frames


def step(label: str):
    print(f"\n{'=' * 60}")
    print(f"  STEP: {label}")
    print(f"{'=' * 60}")


def main():
    parser = argparse.ArgumentParser(description="End-to-end video redaction pipeline.")
    parser.add_argument("--input", required=True, type=Path, help="Path to input MP4")
    parser.add_argument("--target", required=True, help="Text string to redact")
    parser.add_argument("--fps", type=float, default=1.0, help="Frame extraction rate (default: 1)")
    parser.add_argument("--output", type=Path, default=Path("output/redacted.mp4"),
                        help="Output MP4 path (default: output/redacted.mp4)")
    parser.add_argument("--frames-dir", type=Path, default=Path("frames"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    wall_start = time.time()

    step("1/4 — Extract frames")
    t0 = time.time()
    frame_count = extract_frames(args.input, args.fps, args.frames_dir)
    print(f"  Done in {time.time() - t0:.1f}s")

    step("2/4 — Detect bounding boxes (Gemini 2.5 Flash via OpenRouter)")
    t0 = time.time()
    detect_boxes(args.target, args.frames_dir, args.results_dir)
    print(f"  Done in {time.time() - t0:.1f}s")

    step("3/4 — Interpolate boxes to every video frame")
    t0 = time.time()
    video_fps, total_video_frames = get_video_fps(args.input)
    interpolate_boxes(
        detections_path=args.results_dir / "detections.json",
        total_frames=total_video_frames,
        source_fps=args.fps,
        video_fps=video_fps,
        results_dir=args.results_dir,
        frames_dir=args.frames_dir,
    )
    print(f"  Done in {time.time() - t0:.1f}s")

    step("4/4 — Render redacted video")
    t0 = time.time()
    render_boxes(
        input_path=args.input,
        boxes_path=args.results_dir / "interpolated_boxes.json",
        output_path=args.output,
    )
    print(f"  Done in {time.time() - t0:.1f}s")

    elapsed = time.time() - wall_start
    print(f"\nPipeline complete in {elapsed:.1f}s — output: {args.output}")


if __name__ == "__main__":
    main()

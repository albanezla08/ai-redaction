"""
Interpolate bounding box detections to every video frame using optical flow.

Drop-in replacement for interpolate_boxes.py. Instead of linear interpolation
between keyframe coordinates, it computes dense optical flow between consecutive
extracted frames and propagates each box by the measured pixel displacement.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def src_to_vf(src_frame: int, video_fps: float, source_fps: float) -> int:
    return round(src_frame * video_fps / source_fps)


def compute_optical_flow(frame_a: Path, frame_b: Path) -> np.ndarray:
    """Return dense Farneback optical flow (H x W x 2) from frame_a to frame_b."""
    img_a = cv2.imread(str(frame_a), cv2.IMREAD_GRAYSCALE)
    img_b = cv2.imread(str(frame_b), cv2.IMREAD_GRAYSCALE)
    if img_a is None or img_b is None:
        raise FileNotFoundError(f"Could not read {frame_a} or {frame_b}")
    # TODO: tune pyr_scale / winsize for different content types (fast motion vs. slow scroll)
    return cv2.calcOpticalFlowFarneback(
        img_a, img_b, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
    )


def sample_flow_in_box(flow: np.ndarray, box: dict) -> tuple[float, float]:
    """Return median (dx, dy) displacement within the bounding box region."""
    H, W = flow.shape[:2]
    x1 = max(0, box["x"])
    y1 = max(0, box["y"])
    x2 = min(W, box["x"] + box["w"])
    y2 = min(H, box["y"] + box["h"])
    if x2 <= x1 or y2 <= y1:
        return 0.0, 0.0
    roi = flow[y1:y2, x1:x2]
    # Median is more robust than mean against foreground motion inside the box
    return float(np.median(roi[:, :, 0])), float(np.median(roi[:, :, 1]))


def advance_box(box: dict, dx: float, dy: float) -> dict:
    """Translate a box by (dx, dy), keeping size constant."""
    # TODO: track box corners with sparse LK flow to capture scale/rotation changes
    return {"x": round(box["x"] + dx), "y": round(box["y"] + dy), "w": box["w"], "h": box["h"]}


def interpolate_boxes_optical_flow(
    detections_path: Path,
    total_frames: int,
    source_fps: float,
    video_fps: float,
    frames_dir: Path,
    results_dir: Path,
) -> dict[str, list[dict]]:
    raw: list[dict] = json.loads(detections_path.read_text())

    # Keyframes: source frames that have at least one detected box
    keyframes_src: dict[int, list[dict]] = {
        entry["frame"]: entry["boxes"]
        for entry in raw
        if entry["boxes"]
    }
    if not keyframes_src:
        print("No detections found — nothing to interpolate.", file=sys.stderr)
        results_dir.mkdir(parents=True, exist_ok=True)
        output_path = results_dir / "interpolated_boxes.json"
        output_path.write_text("{}")
        return {}

    # 2 source-frame gap limit (same rule as interpolate_boxes.py)
    max_source_gap = 2 * source_fps

    sorted_kf = sorted(keyframes_src.keys())
    interpolated: dict[str, list[dict]] = {}

    for i in range(len(sorted_kf) - 1):
        src_a = sorted_kf[i]
        src_b = sorted_kf[i + 1]
        boxes_a = keyframes_src[src_a]
        boxes_b = keyframes_src[src_b]

        if (src_b - src_a) > max_source_gap:
            continue

        # TODO: use IoU-based matching to pair boxes across keyframes more robustly
        pair_count = min(len(boxes_a), len(boxes_b))

        # Running tracked positions — start at keyframe A's boxes
        current_boxes = [dict(b) for b in boxes_a[:pair_count]]

        print(f"  Propagating source frames {src_a} -> {src_b} ({pair_count} box(es))")

        for k in range(src_a, src_b):
            frame_k = frames_dir / f"frame_{k:04d}.png"
            frame_k1 = frames_dir / f"frame_{k + 1:04d}.png"

            if not frame_k.exists() or not frame_k1.exists():
                print(
                    f"    Warning: missing frame {k} or {k + 1}, stopping propagation for this interval",
                    file=sys.stderr,
                )
                break

            try:
                flow = compute_optical_flow(frame_k, frame_k1)
            except FileNotFoundError as e:
                print(f"    Warning: {e}", file=sys.stderr)
                break

            displacements = [sample_flow_in_box(flow, box) for box in current_boxes]

            vf_k = src_to_vf(k, video_fps, source_fps)
            vf_k1 = src_to_vf(k + 1, video_fps, source_fps)

            # Distribute displacement linearly across the video frames in (vf_k, vf_k1]
            span = vf_k1 - vf_k
            for vf in range(vf_k + 1, vf_k1 + 1):
                t = (vf - vf_k) / span
                frame_boxes = [
                    advance_box(current_boxes[j], displacements[j][0] * t, displacements[j][1] * t)
                    for j in range(pair_count)
                ]
                existing = interpolated.get(str(vf), [])
                interpolated[str(vf)] = existing + frame_boxes

            dx_str = ", ".join(f"({d[0]:+.1f}, {d[1]:+.1f})" for d in displacements)
            print(f"    frame {k}->{k + 1}: displacement {dx_str} px — {span} video frames filled")

            # Advance tracked positions by the full source-frame displacement
            current_boxes = [
                advance_box(current_boxes[j], displacements[j][0], displacements[j][1])
                for j in range(pair_count)
            ]

    # Anchor detected boxes at their exact video frame positions, overriding propagated values
    for src in sorted_kf:
        vf = src_to_vf(src, video_fps, source_fps)
        interpolated[str(vf)] = keyframes_src[src]

    results_dir.mkdir(parents=True, exist_ok=True)
    output_path = results_dir / "interpolated_boxes.json"
    output_path.write_text(json.dumps(interpolated, indent=2))

    print(f"\nOptical flow interpolation complete: {len(interpolated)} video frame(s) covered out of {total_frames}.")
    print(f"Saved to {output_path}")
    return interpolated


def main():
    parser = argparse.ArgumentParser(
        description="Interpolate keyframe detections to every video frame using optical flow."
    )
    parser.add_argument("--detections", type=Path, default=Path("results/detections.json"),
                        help="Path to detections.json (default: results/detections.json)")
    parser.add_argument("--total-frames", type=int, required=True,
                        help="Total number of frames in the original video")
    parser.add_argument("--source-fps", type=float, default=1.0,
                        help="FPS used during frame extraction (default: 1)")
    parser.add_argument("--video-fps", type=float, default=30.0,
                        help="Original video FPS (default: 30)")
    parser.add_argument("--frames-dir", type=Path, default=Path("frames"),
                        help="Directory containing extracted frame PNGs (default: frames/)")
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="Directory to write interpolated_boxes.json (default: results/)")
    args = parser.parse_args()

    for p, label in [(args.detections, "detections file"), (args.frames_dir, "frames directory")]:
        if not p.exists():
            print(f"{label.capitalize()} not found: {p}", file=sys.stderr)
            sys.exit(1)

    interpolate_boxes_optical_flow(
        args.detections,
        args.total_frames,
        args.source_fps,
        args.video_fps,
        args.frames_dir,
        args.results_dir,
    )


if __name__ == "__main__":
    main()

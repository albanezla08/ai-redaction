"""Interpolate bounding box detections from keyframes to every video frame."""

import argparse
import json
import sys
from pathlib import Path


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def interpolate_box(box_a: dict, box_b: dict, t: float) -> dict:
    return {
        "x": round(lerp(box_a["x"], box_b["x"], t)),
        "y": round(lerp(box_a["y"], box_b["y"], t)),
        "w": round(lerp(box_a["w"], box_b["w"], t)),
        "h": round(lerp(box_a["h"], box_b["h"], t)),
    }


def interpolate_boxes(
    detections_path: Path,
    total_frames: int,
    source_fps: float,
    video_fps: float,
    results_dir: Path,
) -> dict[str, list[dict]]:
    raw = json.loads(detections_path.read_text())

    # Build a mapping: source keyframe index (1-based) -> list of boxes
    # Source frame N corresponds to video frame round(N * video_fps / source_fps)
    keyframes: dict[int, list[dict]] = {}
    for entry in raw:
        src_frame = entry["frame"]
        video_frame = round(src_frame * video_fps / source_fps)
        keyframes[video_frame] = entry["boxes"]

    # Maximum source-frame gap beyond which we stop interpolating (2 seconds of source frames)
    max_source_gap = 2 * source_fps
    # Convert max gap to video frames
    max_video_gap = round(max_source_gap * video_fps / source_fps)

    sorted_keys = sorted(keyframes.keys())

    # For each pair of consecutive keyframes that have boxes, interpolate
    # TODO: add scene-change detection to avoid interpolating across cuts
    interpolated: dict[str, list[dict]] = {}

    for kf in sorted_keys:
        if keyframes[kf]:
            interpolated[str(kf)] = keyframes[kf]

    for i in range(len(sorted_keys) - 1):
        kf_a = sorted_keys[i]
        kf_b = sorted_keys[i + 1]
        boxes_a = keyframes[kf_a]
        boxes_b = keyframes[kf_b]

        # Only interpolate if both keyframes have boxes and gap is within limit
        if not boxes_a or not boxes_b:
            continue
        if (kf_b - kf_a) > max_video_gap:
            continue

        # Match boxes between keyframes by index (assumes stable detection count)
        # TODO: use IoU-based matching to pair boxes across frames more robustly
        pair_count = min(len(boxes_a), len(boxes_b))

        for vf in range(kf_a + 1, kf_b):
            t = (vf - kf_a) / (kf_b - kf_a)
            frame_boxes = [
                interpolate_box(boxes_a[j], boxes_b[j], t)
                for j in range(pair_count)
            ]
            existing = interpolated.get(str(vf), [])
            interpolated[str(vf)] = existing + frame_boxes

    output_path = results_dir / "interpolated_boxes.json"
    results_dir.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(interpolated, indent=2))

    filled = len(interpolated)
    print(f"Interpolated boxes for {filled} video frame(s) out of {total_frames} total.")
    print(f"Saved to {output_path}")
    return interpolated


def main():
    parser = argparse.ArgumentParser(description="Interpolate keyframe detections to every video frame.")
    parser.add_argument("--detections", type=Path, default=Path("results/detections.json"),
                        help="Path to detections.json")
    parser.add_argument("--total-frames", type=int, required=True,
                        help="Total number of frames in the original video")
    parser.add_argument("--source-fps", type=float, default=1.0,
                        help="FPS used during frame extraction (default: 1)")
    parser.add_argument("--video-fps", type=float, default=30.0,
                        help="Original video FPS (default: 30)")
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="Directory to write interpolated_boxes.json")
    args = parser.parse_args()

    if not args.detections.exists():
        print(f"Detections file not found: {args.detections}", file=sys.stderr)
        sys.exit(1)

    interpolate_boxes(
        args.detections,
        args.total_frames,
        args.source_fps,
        args.video_fps,
        args.results_dir,
    )


if __name__ == "__main__":
    main()

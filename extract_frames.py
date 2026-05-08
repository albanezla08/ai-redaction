"""Extract frames from an MP4 video using FFmpeg."""

import argparse
import subprocess
import sys
from pathlib import Path


def extract_frames(input_path: Path, fps: float, frames_dir: Path) -> int:
    frames_dir.mkdir(parents=True, exist_ok=True)

    output_pattern = str(frames_dir / "frame_%04d.png")

    # TODO: is this the most up-to-date recommended usage of the args, in particular -vf
    cmd = [
        "ffmpeg",
        "-i", str(input_path),
        "-vf", f"fps={fps}",
        output_pattern,
        "-y",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"FFmpeg error:\n{result.stderr}", file=sys.stderr)
        sys.exit(1)

    frames = sorted(frames_dir.glob("frame_*.png"))
    count = len(frames)
    print(f"Extracted {count} frames to {frames_dir}/")
    return count


def main():
    parser = argparse.ArgumentParser(description="Extract frames from an MP4 video.")
    parser.add_argument("--input", required=True, type=Path, help="Path to input MP4 file")
    parser.add_argument("--fps", type=float, default=1.0, help="Frames per second to extract (default: 1)")
    parser.add_argument("--frames-dir", type=Path, default=Path("frames"), help="Directory to write frames into")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    extract_frames(args.input, args.fps, args.frames_dir)


if __name__ == "__main__":
    main()

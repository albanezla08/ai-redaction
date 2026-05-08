"""Detect bounding boxes for a target string in extracted frames via Gemini 2.5 Flash."""

import argparse
import base64
import json
import os
import struct
import sys
from pathlib import Path

from openai import OpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "google/gemini-3.1-pro-preview"
PAD = 10


def encode_image(image_path: Path) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def build_prompt(target: str) -> str:
    return (
        f'Detect every visible instance of the text "{target}" in this image. '
        'Return a JSON array where each element has a "box_2d" field containing '
        "[y_min, x_min, y_max, x_max] as normalized integer coordinates from 0 to 1000, "
        'and a "label" field with a brief description of the instance. '
        'Example: [{"box_2d": [50, 200, 150, 600], "label": "header text"}]. '
        "If no instances are found, return []. "
        "Return only valid JSON with no other text, markdown, or explanation."
    )


def pad_box(box: dict, pad: int = PAD) -> dict:
    return {
        "x": max(0, box["x"] - pad),
        "y": max(0, box["y"] - pad),
        "w": box["w"] + 2 * pad,
        "h": box["h"] + 2 * pad,
    }


def get_png_dimensions(image_path: Path) -> tuple[int, int]:
    # PNG IHDR chunk: 8-byte signature + 4-byte length + 4-byte type, then width/height as big-endian uint32
    with open(image_path, "rb") as f:
        f.seek(16)
        width = struct.unpack(">I", f.read(4))[0]
        height = struct.unpack(">I", f.read(4))[0]
    return width, height


def parse_boxes(raw: str, width: int, height: int) -> list[dict]:
    # Strip markdown code fences if the model wraps the JSON
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    items = json.loads(text)
    boxes = []
    for item in items:
        y_min, x_min, y_max, x_max = item["box_2d"]
        boxes.append({
            "x": round((x_min / 1000) * width),
            "y": round((y_min / 1000) * height),
            "w": round(((x_max - x_min) / 1000) * width),
            "h": round(((y_max - y_min) / 1000) * height),
        })
    return boxes


def extract_usage(response) -> dict:
    u = response.usage
    if u is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost": None}
    extra = u.model_extra or {}
    cost_details = extra.get("cost_details") or {}
    return {
        "prompt_tokens": u.prompt_tokens,
        "completion_tokens": u.completion_tokens,
        "total_tokens": u.total_tokens,
        # OpenRouter returns cost (USD) as a non-standard field on the usage object
        "cost": extra.get("cost"),
        "upstream_inference_cost": cost_details.get("upstream_inference_cost"),
    }


# TODO: look into translating gemini calls to openrouter calls
# TODO: can gemini tools such as code execution be used with current approach
def detect_in_frame(client: OpenAI, image_path: Path, target: str) -> tuple[list[dict], str, dict]:
    b64 = encode_image(image_path)
    prompt = build_prompt(target)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    )

    width, height = get_png_dimensions(image_path)
    raw = response.choices[0].message.content or "[]"
    try:
        boxes = parse_boxes(raw, width, height)
    except (json.JSONDecodeError, ValueError, KeyError):
        # TODO: add retry logic or fallback parsing for malformed model output
        print(f"  Warning: could not parse response for {image_path.name}, treating as empty", file=sys.stderr)
        boxes = []

    padded = [pad_box(b) for b in boxes]
    return padded, raw, extract_usage(response)


def detect_boxes(target: str, frames_dir: Path, results_dir: Path) -> list[dict]:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("OPENROUTER_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)

    frames = sorted(frames_dir.glob("frame_*.png"))
    if not frames:
        print(f"No frames found in {frames_dir}/", file=sys.stderr)
        sys.exit(1)

    results_dir.mkdir(parents=True, exist_ok=True)
    detections: list[dict] = []
    raw_responses: list[dict] = []
    usage_calls: list[dict] = []

    for i, frame_path in enumerate(frames, start=1):
        print(f"Processing frame {i}/{len(frames)}: {frame_path.name}")
        boxes, raw, usage = detect_in_frame(client, frame_path, target)
        detections.append({"frame": i, "boxes": boxes})
        raw_responses.append({"frame": i, "raw": raw})
        usage_calls.append({"frame": i, **usage})
        cost_str = f"${usage['cost']:.6f}" if usage["cost"] is not None else "n/a"
        print(f"  Found {len(boxes)} box(es) | tokens: {usage['total_tokens']} | cost: {cost_str}")

    total_prompt = sum(c["prompt_tokens"] for c in usage_calls)
    total_completion = sum(c["completion_tokens"] for c in usage_calls)
    costs = [c["cost"] for c in usage_calls if c["cost"] is not None]
    upstream_costs = [c["upstream_inference_cost"] for c in usage_calls if c.get("upstream_inference_cost") is not None]
    usage_report = {
        "calls": usage_calls,
        "totals": {
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "total_tokens": total_prompt + total_completion,
            "cost": round(sum(costs), 8) if costs else None,
            "upstream_inference_cost": round(sum(upstream_costs), 8) if upstream_costs else None,
        },
    }

    detections_path = results_dir / "detections.json"
    raw_path = results_dir / "raw_responses.json"
    usage_path = results_dir / "usage.json"

    detections_path.write_text(json.dumps(detections, indent=2))
    raw_path.write_text(json.dumps(raw_responses, indent=2))
    usage_path.write_text(json.dumps(usage_report, indent=2))

    total_cost = usage_report["totals"]["cost"]
    total_cost_str = f"${total_cost:.6f}" if total_cost is not None else "n/a"
    print(f"\nDetections saved to {detections_path}")
    print(f"Raw responses saved to {raw_path}")
    print(f"Usage saved to {usage_path} | total tokens: {usage_report['totals']['total_tokens']} | total cost: {total_cost_str}")
    return detections


def main():
    parser = argparse.ArgumentParser(description="Detect target string bounding boxes in frames via Gemini.")
    parser.add_argument("--target", required=True, help="Text string to redact")
    parser.add_argument("--frames-dir", type=Path, default=Path("frames"), help="Directory containing frame PNGs")
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Directory to write detection results")
    args = parser.parse_args()

    detect_boxes(args.target, args.frames_dir, args.results_dir)


if __name__ == "__main__":
    main()

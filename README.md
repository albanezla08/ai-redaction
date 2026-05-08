# AI Video Redaction Pipeline

Automatically detects and redacts a target text string from an MP4 video using Gemini 2.5 Flash (via OpenRouter) for frame-level detection and OpenCV for rendering.

## How it works

1. **extract_frames** — FFmpeg extracts 1 frame/second (configurable) as PNGs.
2. **detect_boxes** — Each frame is sent to Gemini 2.5 Flash, which returns bounding boxes for the target text.
3. **interpolate_boxes** — Keyframe detections are linearly interpolated to every video frame.
4. **render_boxes** — OpenCV draws filled black rectangles over each detected region and writes the output MP4.

## Setup

### Prerequisites

- Python 3.11+
- FFmpeg (must be on your `PATH`)
- An [OpenRouter](https://openrouter.ai) account and API key

### Install dependencies

```bash
cd redaction
pip install -r requirements.txt
```

### Set the API key

Copy `.env.example` to `.env` and fill in your key:

```bash
cp .env.example .env
# edit .env and set OPENROUTER_API_KEY=sk-or-...
```

Then export it in your shell before running any script:

```bash
export OPENROUTER_API_KEY=sk-or-your-key-here
```

Or use a tool like `direnv` to load `.env` automatically.

## Running the full pipeline

```bash
python pipeline.py \
  --input /path/to/video.mp4 \
  --target "CONFIDENTIAL" \
  --fps 1 \
  --output output/redacted.mp4
```

| Flag | Default | Description |
|------|---------|-------------|
| `--input` | *(required)* | Path to the source MP4 |
| `--target` | *(required)* | Exact text string to redact |
| `--fps` | `1` | Frames per second to sample for detection |
| `--output` | `output/redacted.mp4` | Path for the redacted output video |

## Running each step individually

### 1. Extract frames

```bash
python extract_frames.py --input video.mp4 --fps 1 --frames-dir frames/
```

### 2. Detect bounding boxes

```bash
python detect_boxes.py --target "CONFIDENTIAL" --frames-dir frames/ --results-dir results/
```

Outputs:
- `results/detections.json` — bounding boxes per sampled frame
- `results/raw_responses.json` — raw LLM output for debugging

### 3. Interpolate to every video frame

```bash
python interpolate_boxes.py \
  --detections results/detections.json \
  --total-frames 900 \
  --source-fps 1 \
  --video-fps 30
```

Outputs `results/interpolated_boxes.json`.

### 4. Render redacted video

```bash
python render_boxes.py \
  --input video.mp4 \
  --boxes results/interpolated_boxes.json \
  --output output/redacted.mp4
```

## Known limitations

- **Variable frame rates (VFR)** are not supported. The pipeline assumes a constant frame rate throughout. VFR videos should be converted to CFR with FFmpeg before processing.
- **Variable resolution** is not handled. All frames are assumed to be the same resolution as the source video.
- **Audio is not preserved** in the output. The rendered MP4 contains video only. Mux the original audio back in with FFmpeg if needed: `ffmpeg -i output/redacted.mp4 -i original.mp4 -c copy -map 0:v -map 1:a final.mp4`
- **Detection accuracy** depends entirely on Gemini's ability to read text in each frame. Small, blurry, or rotated text may be missed.
- **Box matching across frames** uses index order rather than IoU overlap, so interpolation may drift if the number of detected instances changes between keyframes.

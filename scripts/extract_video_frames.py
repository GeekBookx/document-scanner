from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from tqdm import tqdm


VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv"}


def iter_videos(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.rglob("*") if path.suffix.lower() in VIDEO_EXTENSIONS)


def extract_frames(video_path: Path, input_root: Path, output_dir: Path, every: int, max_frames: int | None) -> int:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    relative = video_path.relative_to(input_root).with_suffix("")
    target_dir = output_dir / relative
    target_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % every == 0:
            output_path = target_dir / f"frame_{frame_index:06d}.jpg"
            cv2.imwrite(str(output_path), frame)
            saved += 1
            if max_frames is not None and saved >= max_frames:
                break
        frame_index += 1

    capture.release()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract sampled frames from SmartDoc videos.")
    parser.add_argument("input_dir", help="Directory containing videos.")
    parser.add_argument("--output-dir", default="data/samples/smartdoc_frames", help="Output directory for extracted JPG frames.")
    parser.add_argument("--every", type=int, default=30, help="Save every Nth frame.")
    parser.add_argument("--max-frames-per-video", type=int, default=8, help="Maximum saved frames per video.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    videos = iter_videos(input_dir)
    if not videos:
        raise SystemExit(f"No videos found under {input_dir}")

    total = 0
    for video in tqdm(videos, desc="Extracting videos"):
        total += extract_frames(video, input_dir, output_dir, max(1, args.every), args.max_frames_per_video)
    print(f"Extracted {total} frames to {output_dir}")


if __name__ == "__main__":
    main()

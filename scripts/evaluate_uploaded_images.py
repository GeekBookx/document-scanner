from __future__ import annotations

import json
import sys
import time
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.document_scanner import ScannerConfig, process_image, read_image, save_scan_result


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DEFAULT_INPUT_DIR = ROOT_DIR / "data" / "server_images"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "outputs" / "image_eval"


def collect_image_paths(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        return []
    if not input_dir.is_dir():
        raise SystemExit(f"Input path is not a directory: {input_dir}")
    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def make_contact_sheet(records: list[dict], output_dir: Path, key: str) -> None:
    images: list[np.ndarray] = []
    for record in records:
        path = Path(record["outputs"][key])
        image = cv2.imread(str(path))
        if image is None:
            continue
        thumb_width = 360
        scale = thumb_width / float(image.shape[1])
        thumb = cv2.resize(image, (thumb_width, max(1, int(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        cv2.putText(
            thumb,
            Path(record["input"]).stem,
            (8, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2,
        )
        images.append(thumb)

    if not images:
        return

    columns = 4
    rows = int(np.ceil(len(images) / columns))
    cell_height = max(image.shape[0] for image in images)
    sheet = np.full((rows * cell_height, columns * 360, 3), 245, dtype=np.uint8)
    for index, image in enumerate(images):
        row, column = divmod(index, columns)
        y = row * cell_height
        x = column * 360
        sheet[y : y + image.shape[0], x : x + image.shape[1]] = image
    cv2.imwrite(str(output_dir / f"contact_sheet_{key}.jpg"), sheet)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a directory of images with the scanner.")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR), help="Directory containing images to evaluate.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for result images and summary.")
    parser.add_argument("--detector", choices=("auto", "docufcn", "opencv"), default="opencv")
    parser.add_argument("--focus-points-json", default=None, help="JSON object mapping image filename to [x, y].")
    parser.add_argument("--no-refine-docufcn", action="store_true")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser()
    image_paths = collect_image_paths(input_dir)
    if not image_paths:
        extensions = ", ".join(sorted(IMAGE_EXTENSIONS))
        raise SystemExit(
            f"No images found under {input_dir}. Supported extensions: {extensions}. "
            "Run `python scripts/create_demo_image.py` and retry with `--input-dir data/samples`, "
            "or pass another image directory."
        )

    output_dir = Path(args.output_dir)
    focus_points = {}
    if args.focus_points_json:
        focus_points.update(json.loads(Path(args.focus_points_json).read_text(encoding="utf-8")))
    output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for image_path in image_paths:
        started = time.perf_counter()
        focus_point = focus_points.get(image_path.name)
        config = ScannerConfig(
            detector=args.detector,
            docufcn_min_confidence=0.50,
            docufcn_timeout_seconds=90,
            focus_point=None if focus_point is None else (float(focus_point[0]), float(focus_point[1])),
            refine_docufcn_edges=not args.no_refine_docufcn,
        )
        result = process_image(read_image(image_path), config)
        metadata = save_scan_result(result, output_dir, image_path.stem)
        metadata["input"] = str(image_path)
        metadata["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        records.append(metadata)
        print(
            f"{image_path.name}: found={result.found} detector={result.detector} "
            f"method={result.method} confidence={result.confidence} "
            f"focus={result.focus_point} refine={result.refinement_method} error={result.detector_error}"
        )

    summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "detector": args.detector,
        "focus_points": focus_points,
        "total": len(records),
        "found": sum(1 for record in records if record.get("found")),
        "docufcn": sum(1 for record in records if str(record.get("detector", "")).endswith("doc_ufcn")),
        "docufcn_refined": sum(1 for record in records if record.get("method") == "doc_ufcn_edge_refined"),
        "opencv_fallback": sum(1 for record in records if record.get("detector") == "opencv_fallback"),
        "records": records,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for key in ("detected", "warped", "scanned"):
        make_contact_sheet(records, output_dir, key)
    print(json.dumps({k: v for k, v in summary.items() if k != "records"} | {"summary": str(summary_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2


def iter_predictions(predictions: Any) -> list[dict[str, Any]]:
    if isinstance(predictions, tuple) and predictions:
        predictions = predictions[0]
    if isinstance(predictions, dict):
        items = []
        for key, value in predictions.items():
            if str(key) in {"0", "background"}:
                continue
            if isinstance(value, list):
                items.extend(item for item in value if isinstance(item, dict))
        return items
    if isinstance(predictions, list):
        return [item for item in predictions if isinstance(item, dict)]
    return []


def normalize_polygon(polygon: Any) -> list[list[float]] | None:
    if not isinstance(polygon, list) or len(polygon) < 4:
        return None
    normalized = []
    for point in polygon:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return None
        normalized.append([float(point[0]), float(point[1])])
    return normalized


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Teklia Doc-UFCN generic page detection on one image.")
    parser.add_argument("image", help="Input image path.")
    parser.add_argument("--min-confidence", type=float, default=0.50)
    args = parser.parse_args()

    image_path = Path(args.image)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        print(json.dumps({"found": False, "reason": "cannot_read_image"}))
        return 0

    started = time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        try:
            from doc_ufcn import models
            from doc_ufcn.main import DocUFCN
        except Exception as exc:
            print(json.dumps({"found": False, "reason": f"doc_ufcn_import_failed: {exc}"}))
            return 2

        try:
            model_path, parameters = models.download_model("generic-page")
            model = DocUFCN(len(parameters["classes"]), parameters["input_size"], "cpu")
            model.load(model_path, parameters["mean"], parameters["std"])
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            predictions = model.predict(rgb)
        except Exception as exc:
            print(json.dumps({"found": False, "reason": f"doc_ufcn_inference_failed: {exc}"}))
            return 2

    candidates = []
    for prediction in iter_predictions(predictions):
        polygon = normalize_polygon(prediction.get("polygon"))
        if polygon is None:
            continue
        confidence = prediction.get("confidence")
        confidence_value = None if confidence is None else float(confidence)
        if confidence_value is not None and confidence_value < args.min_confidence:
            continue
        candidates.append(
            {
                "confidence": confidence_value,
                "polygon": polygon,
            }
        )

    if not candidates:
        print(json.dumps({"found": False, "reason": "no_page_prediction"}))
        return 0

    def score(candidate: dict[str, Any]) -> float:
        confidence = candidate["confidence"] if candidate["confidence"] is not None else 0.0
        return float(confidence)

    best = max(candidates, key=score)
    print(
        json.dumps(
            {
                "found": True,
                "confidence": best["confidence"],
                "polygon": best["polygon"],
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

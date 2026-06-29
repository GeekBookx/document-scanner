from __future__ import annotations

import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2

from docufcn_infer import iter_predictions, normalize_polygon


def load_model() -> tuple[Any, Any]:
    with contextlib.redirect_stdout(sys.stderr):
        from doc_ufcn import models
        from doc_ufcn.main import DocUFCN

        model_path, parameters = models.download_model("generic-page")
        model = DocUFCN(len(parameters["classes"]), parameters["input_size"], "cpu")
        model.load(model_path, parameters["mean"], parameters["std"])
    return model, parameters


def detect(model: Any, image_path: Path, min_confidence: float) -> dict[str, Any]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return {"found": False, "reason": "cannot_read_image"}

    started = time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        predictions = model.predict(rgb)

    candidates = []
    for prediction in iter_predictions(predictions):
        polygon = normalize_polygon(prediction.get("polygon"))
        if polygon is None:
            continue
        confidence = prediction.get("confidence")
        confidence_value = None if confidence is None else float(confidence)
        if confidence_value is not None and confidence_value < min_confidence:
            continue
        candidates.append({"confidence": confidence_value, "polygon": polygon})

    if not candidates:
        return {"found": False, "reason": "no_page_prediction"}

    best = max(candidates, key=lambda item: float(item["confidence"] or 0.0))
    return {
        "found": True,
        "confidence": best["confidence"],
        "polygon": best["polygon"],
        "candidates": candidates,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def write_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    try:
        model, _ = load_model()
    except Exception as exc:
        write_json({"ready": False, "reason": f"doc_ufcn_load_failed: {exc}"})
        return 2

    write_json({"ready": True})
    for line in sys.stdin:
        try:
            request = json.loads(line)
            image_path = Path(request["image_path"])
            min_confidence = float(request.get("min_confidence", 0.50))
            write_json(detect(model, image_path, min_confidence))
        except Exception as exc:
            write_json({"found": False, "reason": f"doc_ufcn_worker_error: {exc}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

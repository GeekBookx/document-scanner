from __future__ import annotations

import json
import os
import select
import subprocess
import tempfile
import threading
import atexit
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DOCUFCN_PYTHON = BASE_DIR / ".venv-docufcn" / "bin" / "python"
DEFAULT_DOCUFCN_SCRIPT = BASE_DIR / "scripts" / "docufcn_infer.py"
DEFAULT_DOCUFCN_WORKER = BASE_DIR / "scripts" / "docufcn_worker.py"


@dataclass(frozen=True)
class DocUFCNDetection:
    quad: np.ndarray
    confidence: float | None
    raw_polygon: list[list[float]]
    candidate_count: int
    selection_reason: str
    focus_point: tuple[float, float] | None = None


@dataclass(frozen=True)
class DocUFCNFailure:
    reason: str


class DocUFCNWorker:
    def __init__(self, python_path: Path, worker_path: Path, startup_timeout_seconds: int) -> None:
        self.python_path = python_path
        self.worker_path = worker_path
        self.process = subprocess.Popen(
            [str(python_path), str(worker_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            cwd=str(BASE_DIR),
        )
        ready = self._read_payload(startup_timeout_seconds)
        if not ready.get("ready"):
            reason = ready.get("reason") or "docufcn_worker_start_failed"
            self.close()
            raise RuntimeError(str(reason))

    def _read_payload(self, timeout_seconds: int) -> dict:
        if self.process.stdout is None:
            raise RuntimeError("docufcn_worker_stdout_unavailable")
        readable, _, _ = select.select([self.process.stdout], [], [], timeout_seconds)
        if not readable:
            self.close()
            raise TimeoutError("docufcn_worker_timeout")
        line = self.process.stdout.readline()
        if not line:
            return {"found": False, "reason": "docufcn_worker_exited"}
        return json.loads(line)

    def detect(self, image_path: Path, min_confidence: float, timeout_seconds: int) -> dict:
        if self.process.poll() is not None:
            raise RuntimeError("docufcn_worker_exited")
        if self.process.stdin is None:
            raise RuntimeError("docufcn_worker_stdin_unavailable")

        request = {"image_path": str(image_path), "min_confidence": min_confidence}
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        return self._read_payload(timeout_seconds)

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()


_WORKER_LOCK = threading.RLock()
_WORKER: DocUFCNWorker | None = None


def docufcn_available() -> bool:
    python_path = Path(os.environ.get("DOCUFCN_PYTHON", DEFAULT_DOCUFCN_PYTHON))
    script_path = Path(os.environ.get("DOCUFCN_WORKER", DEFAULT_DOCUFCN_WORKER))
    return python_path.is_file() and script_path.is_file()


def close_docufcn_worker() -> None:
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is not None:
            _WORKER.close()
            _WORKER = None


atexit.register(close_docufcn_worker)


def get_docufcn_worker(timeout_seconds: int) -> DocUFCNWorker:
    global _WORKER
    python_path = Path(os.environ.get("DOCUFCN_PYTHON", DEFAULT_DOCUFCN_PYTHON))
    worker_path = Path(os.environ.get("DOCUFCN_WORKER", DEFAULT_DOCUFCN_WORKER))
    with _WORKER_LOCK:
        if _WORKER is None or _WORKER.process.poll() is not None:
            _WORKER = DocUFCNWorker(python_path, worker_path, timeout_seconds)
        return _WORKER


def run_docufcn_worker(
    image_path: Path,
    *,
    min_confidence: float,
    timeout_seconds: int,
) -> dict:
    with _WORKER_LOCK:
        try:
            worker = get_docufcn_worker(timeout_seconds)
            return worker.detect(image_path, min_confidence, timeout_seconds)
        except Exception as exc:
            close_docufcn_worker()
            return {"found": False, "reason": str(exc)}


def polygon_to_quad(polygon: list[list[float]]) -> np.ndarray | None:
    points = np.asarray(polygon, dtype="float32")
    if points.ndim != 2 or points.shape[0] < 4 or points.shape[1] != 2:
        return None

    contour = points.reshape(-1, 1, 2)
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    if perimeter <= 0:
        return None

    for epsilon_ratio in (0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10):
        approx = cv2.approxPolyDP(hull, epsilon_ratio * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_quad_points(approx)

    rect = cv2.minAreaRect(hull)
    width, height = rect[1]
    if min(width, height) <= 1:
        return None

    return order_quad_points(cv2.boxPoints(rect))


def order_quad_points(points: np.ndarray) -> np.ndarray:
    pts = points.reshape(4, 2).astype("float32")
    if np.unique(pts, axis=0).shape[0] != 4:
        raise ValueError("Perspective transform requires four unique points.")

    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    clockwise = pts[np.argsort(angles)]
    start = min(
        range(4),
        key=lambda index: (
            float(clockwise[index][0] + clockwise[index][1]),
            float(clockwise[index][1]),
            float(clockwise[index][0]),
        ),
    )
    return np.roll(clockwise, -start, axis=0).astype("float32")


def clip_quad_to_image(quad: np.ndarray, image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    clipped = quad.copy().astype("float32")
    clipped[:, 0] = np.clip(clipped[:, 0], 0, max(0, width - 1))
    clipped[:, 1] = np.clip(clipped[:, 1], 0, max(0, height - 1))
    return clipped


def _confidence_value(confidence: Any) -> float:
    if confidence is None:
        return 0.0
    try:
        return float(confidence)
    except (TypeError, ValueError):
        return 0.0


def _candidate_distance(polygon: list[list[float]], focus_point: tuple[float, float]) -> tuple[bool, float]:
    contour = np.asarray(polygon, dtype="float32").reshape(-1, 1, 2)
    signed_distance = cv2.pointPolygonTest(contour, focus_point, True)
    return signed_distance >= 0, 0.0 if signed_distance >= 0 else abs(float(signed_distance))


def _quad_aspect_ratio(quad: np.ndarray) -> float:
    rect = cv2.minAreaRect(quad.reshape(-1, 1, 2).astype("float32"))
    width, height = rect[1]
    if min(width, height) <= 1:
        return 999.0
    return float(max(width, height) / min(width, height))


def _border_contact_ratio(quad: np.ndarray, image: np.ndarray) -> float:
    height, width = image.shape[:2]
    if width <= 1 or height <= 1:
        return 0.0
    tolerance = max(4.0, 0.006 * max(width, height))
    contacts = 0
    for x, y in quad:
        if x <= tolerance or y <= tolerance or x >= width - 1 - tolerance or y >= height - 1 - tolerance:
            contacts += 1
    return contacts / 4.0


def _area_penalty(area_ratio: float) -> float:
    if 0.03 <= area_ratio <= 0.85:
        return 0.0
    if area_ratio > 0.85:
        return (area_ratio - 0.85) * 16.0
    return (0.03 - area_ratio) * 40.0


def _aspect_penalty(aspect_ratio: float) -> float:
    if aspect_ratio <= 6.0:
        return 0.0
    return min(8.0, (aspect_ratio - 6.0) * 1.5)


def _normalize_candidates(payload: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = payload.get("candidates")
    if isinstance(candidates, list) and candidates:
        return [candidate for candidate in candidates if isinstance(candidate, dict)]
    polygon = payload.get("polygon")
    if polygon:
        return [{"confidence": payload.get("confidence"), "polygon": polygon}]
    return []


def select_docufcn_candidate(
    candidates: list[dict[str, Any]],
    image: np.ndarray,
    *,
    min_confidence: float,
    focus_point: tuple[float, float] | None = None,
) -> DocUFCNDetection | DocUFCNFailure:
    detections = collect_docufcn_candidates(
        candidates,
        image,
        min_confidence=min_confidence,
        focus_point=focus_point,
    )
    if not detections:
        return DocUFCNFailure("docufcn_no_valid_candidate")

    return detections[0]


def collect_docufcn_candidates(
    candidates: list[dict[str, Any]],
    image: np.ndarray,
    *,
    min_confidence: float,
    focus_point: tuple[float, float] | None = None,
) -> list[DocUFCNDetection]:
    image_area = float(max(1, image.shape[0] * image.shape[1]))
    diagonal = float(np.hypot(image.shape[1], image.shape[0])) or 1.0
    scored: list[dict[str, Any]] = []

    for candidate in candidates:
        confidence = candidate.get("confidence")
        confidence_score = _confidence_value(confidence)
        if confidence is not None and confidence_score < min_confidence:
            continue

        polygon = candidate.get("polygon")
        quad = polygon_to_quad(polygon)
        if quad is None:
            continue
        quad = clip_quad_to_image(quad, image)
        area_ratio = float(abs(cv2.contourArea(quad.astype("float32"))) / image_area)
        aspect_ratio = _quad_aspect_ratio(quad)
        border_contact = _border_contact_ratio(quad, image)
        base_penalty = _area_penalty(area_ratio) + _aspect_penalty(aspect_ratio) + border_contact * 4.0

        contains_focus = False
        focus_distance = 0.0
        if focus_point is None:
            score = confidence_score
            reason = "confidence"
        else:
            contains_focus, focus_distance = _candidate_distance(polygon, focus_point)
            normalized_distance = focus_distance / diagonal
            if contains_focus:
                score = 100.0 + confidence_score * 8.0 - area_ratio * 6.0 - base_penalty
                reason = "focus_contains"
            else:
                score = confidence_score * 8.0 - normalized_distance * 120.0 - base_penalty
                reason = "focus_nearest"

        scored.append(
            {
                "score": score,
                "reason": reason,
                "quad": quad,
                "confidence": confidence,
                "polygon": polygon,
                "contains_focus": contains_focus,
                "focus_distance": focus_distance,
            }
        )

    scored.sort(key=lambda item: float(item["score"]), reverse=True)
    return [
        DocUFCNDetection(
            quad=item["quad"],
            confidence=None if item["confidence"] is None else float(item["confidence"]),
            raw_polygon=item["polygon"],
            candidate_count=len(scored),
            selection_reason=item["reason"],
            focus_point=focus_point,
        )
        for item in scored
    ]


def detect_document_with_docufcn(
    image: np.ndarray,
    *,
    min_confidence: float = 0.50,
    timeout_seconds: int = 60,
    focus_point: tuple[float, float] | None = None,
) -> DocUFCNDetection | DocUFCNFailure:
    if not docufcn_available():
        return DocUFCNFailure("docufcn_runtime_unavailable")

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp_image:
        temp_path = Path(temp_image.name)
    try:
        if not cv2.imwrite(str(temp_path), image):
            return DocUFCNFailure("temp_image_write_failed")

        payload = run_docufcn_worker(
            temp_path,
            min_confidence=min_confidence,
            timeout_seconds=timeout_seconds,
        )
    finally:
        temp_path.unlink(missing_ok=True)

    if not payload.get("found"):
        return DocUFCNFailure(str(payload.get("reason") or "docufcn_no_page"))

    candidates = _normalize_candidates(payload)
    return select_docufcn_candidate(
        candidates,
        image,
        min_confidence=min_confidence,
        focus_point=focus_point,
    )


def detect_document_candidates_with_docufcn(
    image: np.ndarray,
    *,
    min_confidence: float = 0.50,
    timeout_seconds: int = 60,
    focus_point: tuple[float, float] | None = None,
) -> list[DocUFCNDetection] | DocUFCNFailure:
    if not docufcn_available():
        return DocUFCNFailure("docufcn_runtime_unavailable")

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp_image:
        temp_path = Path(temp_image.name)
    try:
        if not cv2.imwrite(str(temp_path), image):
            return DocUFCNFailure("temp_image_write_failed")

        payload = run_docufcn_worker(
            temp_path,
            min_confidence=min_confidence,
            timeout_seconds=timeout_seconds,
        )
    finally:
        temp_path.unlink(missing_ok=True)

    if not payload.get("found"):
        return DocUFCNFailure(str(payload.get("reason") or "docufcn_no_page"))

    return collect_docufcn_candidates(
        _normalize_candidates(payload),
        image,
        min_confidence=min_confidence,
        focus_point=focus_point,
    )

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from tqdm import tqdm

from src.docufcn_detector import detect_document_candidates_with_docufcn


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class ScannerConfig:
    detector: str = "opencv"
    resize_width: int = 900
    canny_low: int = 50
    canny_high: int = 150
    morph_kernel: int = 5
    min_area_ratio: float = 0.08
    max_area_ratio: float = 0.98
    use_fallback_rect: bool = True
    enhance_scan: bool = True
    docufcn_min_confidence: float = 0.50
    docufcn_timeout_seconds: int = 60
    focus_point: tuple[float, float] | None = None
    refine_docufcn_edges: bool = True
    refine_resize_width: int = 1400
    snap_edges: bool = True


@dataclass
class ScanResult:
    found: bool
    message: str
    method: str
    detector: str
    confidence: float | None
    detector_error: str | None
    candidate_count: int | None
    selection_reason: str | None
    focus_point: tuple[float, float] | None
    refinement_method: str | None
    refinement_score: float | None
    refinement_candidate_count: int | None
    original: np.ndarray
    edge_map: np.ndarray
    detected: np.ndarray
    warped: np.ndarray
    scanned: np.ndarray
    contour_points: list[list[float]] | None
    config: ScannerConfig


@dataclass(frozen=True)
class BoundaryRefinement:
    quad: np.ndarray
    method: str
    score: float
    candidate_count: int


@dataclass(frozen=True)
class DocumentBoundaryCandidate:
    quad: np.ndarray
    method: str
    detector: str
    confidence: float | None
    candidate_count: int | None
    selection_reason: str | None
    refinement_method: str | None
    refinement_score: float | None
    refinement_candidate_count: int | None
    score: float


def read_image(path: Path | str) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def resize_keep_aspect(image: np.ndarray, width: int) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    if width <= 0 or w <= width:
        return image.copy(), 1.0
    ratio = width / float(w)
    resized = cv2.resize(image, (width, int(h * ratio)), interpolation=cv2.INTER_AREA)
    return resized, ratio


def order_points(points: np.ndarray) -> np.ndarray:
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


def preprocess_for_edges(image: np.ndarray, config: ScannerConfig) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, config.canny_low, config.canny_high)

    k = max(1, int(config.morph_kernel))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    closed = cv2.dilate(closed, kernel, iterations=1)
    return closed, gray


def find_document_quad(edge_map: np.ndarray, config: ScannerConfig) -> tuple[np.ndarray | None, str]:
    contours = cv2.findContours(edge_map.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours[0] if len(contours) == 2 else contours[1]
    if not contours:
        return None, "no_contours"

    image_area = float(edge_map.shape[0] * edge_map.shape[1])
    min_area = config.min_area_ratio * image_area
    max_area = config.max_area_ratio * image_area

    candidates = sorted(contours, key=cv2.contourArea, reverse=True)[:20]
    fallback: np.ndarray | None = None
    fallback_area = 0.0

    for contour in candidates:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_points(approx), "contour_quad"

        if area > fallback_area:
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            w, h = rect[1]
            if min(w, h) > 20:
                fallback = order_points(box)
                fallback_area = area

    if config.use_fallback_rect and fallback is not None:
        return fallback, "min_area_rect_fallback"

    return None, "no_quad"


def quad_area(points: np.ndarray) -> float:
    return float(abs(cv2.contourArea(points.reshape(4, 2).astype("float32"))))


def quad_center(points: np.ndarray) -> np.ndarray:
    return points.reshape(4, 2).astype("float32").mean(axis=0)


def quad_aspect_ratio(points: np.ndarray) -> float:
    rect = cv2.minAreaRect(points.reshape(4, 2).astype("float32"))
    width, height = rect[1]
    if min(width, height) <= 1:
        return 999.0
    return float(max(width, height) / min(width, height))


def border_contact_ratio(points: np.ndarray, width: int, height: int) -> float:
    tolerance = max(4.0, 0.006 * max(width, height))
    contacts = 0
    for x, y in points.reshape(4, 2):
        if x <= tolerance or y <= tolerance or x >= width - 1 - tolerance or y >= height - 1 - tolerance:
            contacts += 1
    return contacts / 4.0


def make_refinement_edges(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    blurred = cv2.bilateralFilter(gray, 7, 45, 45)

    active = gray[mask > 0]
    median = float(np.median(active)) if active.size else float(np.median(gray))
    threshold_pairs = {
        (30, 90),
        (45, 135),
        (60, 180),
        (80, 220),
        (int(max(10, 0.55 * median)), int(min(255, 1.45 * median + 20))),
    }

    combined = np.zeros(gray.shape, dtype=np.uint8)
    for low, high in threshold_pairs:
        if low >= high:
            continue
        combined = cv2.bitwise_or(combined, cv2.Canny(blurred, low, high))

    combined = cv2.bitwise_and(combined, mask)
    return combined


def edge_support(edge_map: np.ndarray, points: np.ndarray, radius: int = 3) -> float:
    height, width = edge_map.shape[:2]
    pts = order_points(points).reshape(4, 2)
    supports = []
    for start, end in zip(pts, np.roll(pts, -1, axis=0)):
        length = float(np.linalg.norm(end - start))
        sample_count = max(16, int(length / 8))
        hits = 0
        for alpha in np.linspace(0.0, 1.0, sample_count):
            x, y = start + (end - start) * alpha
            xi = int(round(float(x)))
            yi = int(round(float(y)))
            x1 = max(0, xi - radius)
            x2 = min(width, xi + radius + 1)
            y1 = max(0, yi - radius)
            y2 = min(height, yi + radius + 1)
            if x1 < x2 and y1 < y2 and np.any(edge_map[y1:y2, x1:x2] > 0):
                hits += 1
        supports.append(hits / float(sample_count))
    return float(np.mean(supports)) if supports else 0.0


def rect_fill_ratio(points: np.ndarray) -> float:
    rect = cv2.minAreaRect(points.reshape(4, 2).astype("float32"))
    width, height = rect[1]
    rect_area = float(width * height)
    if rect_area <= 1:
        return 0.0
    return min(1.0, quad_area(points) / rect_area)


def area_score(area_ratio: float) -> float:
    if area_ratio < 0.04 or area_ratio > 0.88:
        return -4.0
    if area_ratio < 0.08:
        return -2.6
    if area_ratio < 0.14:
        return -1.0 + (area_ratio - 0.08) * 10.0
    if 0.14 <= area_ratio <= 0.62:
        return 1.25
    return max(-1.8, 1.25 - (area_ratio - 0.62) * 6.5)


def add_quad_candidate(
    candidates: list[tuple[np.ndarray, str]],
    points: np.ndarray,
    method: str,
    image_area: float,
    width: int,
    height: int,
) -> None:
    try:
        quad = order_points(points)
    except ValueError:
        return

    area_ratio = quad_area(quad) / image_area
    if area_ratio < 0.025 or area_ratio > 0.92:
        return
    if quad_aspect_ratio(quad) > 8.5:
        return
    rect = cv2.minAreaRect(quad.astype("float32"))
    rect_width, rect_height = rect[1]
    if min(rect_width, rect_height) < max(35.0, min(width, height) * 0.035):
        return

    key = tuple(np.round(quad.reshape(-1) / 8.0).astype(int).tolist())
    for existing, _ in candidates:
        existing_key = tuple(np.round(existing.reshape(-1) / 8.0).astype(int).tolist())
        if key == existing_key:
            return
    candidates.append((quad, method))


def score_refinement_quad(
    quad: np.ndarray,
    method: str,
    edge_map: np.ndarray,
    coarse_quad: np.ndarray,
    target_point: np.ndarray,
) -> float:
    height, width = edge_map.shape[:2]
    image_area = float(width * height)
    area_ratio = quad_area(quad) / image_area
    coarse_ratio = quad_area(coarse_quad) / image_area

    edge = edge_support(edge_map, quad)
    fill = rect_fill_ratio(quad)
    center_distance = float(np.linalg.norm(quad_center(quad) - target_point))
    center_score = max(0.0, 1.0 - center_distance / (0.55 * float(np.hypot(width, height))))
    shrink_bonus = max(0.0, min(0.7, coarse_ratio - area_ratio)) if coarse_ratio > 0.45 else 0.0
    border_penalty = border_contact_ratio(quad, width, height)
    aspect_penalty = max(0.0, quad_aspect_ratio(quad) - 4.5) * 0.25

    point_inside = cv2.pointPolygonTest(quad.reshape(-1, 1, 2).astype("float32"), tuple(target_point), False) >= 0
    point_bonus = 0.45 if point_inside else -0.25
    initial_penalty = 0.45 if method == "docufcn_initial" and area_ratio > 0.50 else 0.0
    internal_edge_penalty = 1.9 if method.startswith("edge_") and coarse_ratio > 0.55 and area_ratio < 0.20 else 0.0
    method_bonus = 0.55 if method.startswith("bright_panel") and 0.10 <= area_ratio <= 0.65 else 0.0
    if method.startswith("white_panel") and 0.08 <= area_ratio <= 0.70:
        method_bonus = 0.85

    return (
        edge * 2.9
        + fill * 1.0
        + center_score * 1.1
        + area_score(area_ratio) * 2.0
        + min(area_ratio, 0.55) * 1.6
        + shrink_bonus * 0.45
        + point_bonus
        + method_bonus
        - border_penalty * 2.0
        - aspect_penalty
        - initial_penalty
        - internal_edge_penalty
    )


def refine_quad_with_edges(
    image: np.ndarray,
    coarse_quad: np.ndarray,
    config: ScannerConfig,
) -> BoundaryRefinement | None:
    if not config.refine_docufcn_edges:
        return None

    work, scale = resize_keep_aspect(image, config.refine_resize_width)
    if scale <= 0:
        return None

    height, width = work.shape[:2]
    image_area = float(width * height)
    coarse = order_points(coarse_quad * scale)

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [coarse.astype(np.int32)], 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    mask = cv2.dilate(mask, kernel, iterations=1)

    edges = make_refinement_edges(work, mask)
    target = np.array(
        [width * 0.5, height * 0.5],
        dtype="float32",
    )
    if config.focus_point is not None:
        target = np.array([config.focus_point[0] * scale, config.focus_point[1] * scale], dtype="float32")

    candidates: list[tuple[np.ndarray, str]] = []
    add_quad_candidate(candidates, coarse, "docufcn_initial", image_area, width, height)

    for kernel_size in (3, 5, 9, 13):
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_kernel, iterations=2)
        if kernel_size >= 9:
            closed = cv2.dilate(closed, close_kernel, iterations=1)

        contours = cv2.findContours(closed.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = contours[0] if len(contours) == 2 else contours[1]
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:80]

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < image_area * 0.025 or area > image_area * 0.92:
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue

            for epsilon_ratio in (0.008, 0.012, 0.018, 0.026, 0.038, 0.052):
                approx = cv2.approxPolyDP(contour, epsilon_ratio * perimeter, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    add_quad_candidate(candidates, approx, "edge_contour_quad", image_area, width, height)
                    break

            rect = cv2.minAreaRect(contour)
            rect_width, rect_height = rect[1]
            fill = area / float(max(1.0, rect_width * rect_height))
            if min(rect_width, rect_height) > 40 and fill > 0.28:
                add_quad_candidate(candidates, cv2.boxPoints(rect), "edge_min_area_rect", image_area, width, height)

    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    panel_mask = np.where(((value > 105) & (saturation < 115)), 255, 0).astype(np.uint8)
    panel_mask = cv2.bitwise_and(panel_mask, mask)
    panel_mask = cv2.morphologyEx(panel_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
    panel_mask = cv2.morphologyEx(panel_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19)), iterations=2)
    panel_mask = cv2.dilate(panel_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)), iterations=1)
    panel_contours = cv2.findContours(panel_mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    panel_contours = panel_contours[0] if len(panel_contours) == 2 else panel_contours[1]
    panel_contours = sorted(panel_contours, key=cv2.contourArea, reverse=True)[:30]
    for contour in panel_contours:
        area = cv2.contourArea(contour)
        if area < image_area * 0.035 or area > image_area * 0.90:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        approx = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            add_quad_candidate(candidates, approx, "bright_panel_quad", image_area, width, height)
        rect = cv2.minAreaRect(contour)
        rect_width, rect_height = rect[1]
        fill = area / float(max(1.0, rect_width * rect_height))
        if min(rect_width, rect_height) > 45 and fill > 0.35:
            add_quad_candidate(candidates, cv2.boxPoints(rect), "bright_panel_rect", image_area, width, height)

    white_mask = np.where(((value > 132) & (saturation < 58)), 255, 0).astype(np.uint8)
    white_mask = cv2.bitwise_and(white_mask, mask)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)), iterations=2)
    white_mask = cv2.dilate(white_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)), iterations=1)
    white_contours = cv2.findContours(white_mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    white_contours = white_contours[0] if len(white_contours) == 2 else white_contours[1]
    white_contours = sorted(white_contours, key=cv2.contourArea, reverse=True)[:30]
    for contour in white_contours:
        area = cv2.contourArea(contour)
        if area < image_area * 0.035 or area > image_area * 0.90:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        approx = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            add_quad_candidate(candidates, approx, "white_panel_quad", image_area, width, height)
        rect = cv2.minAreaRect(contour)
        rect_width, rect_height = rect[1]
        fill = area / float(max(1.0, rect_width * rect_height))
        if min(rect_width, rect_height) > 45 and fill > 0.35:
            add_quad_candidate(candidates, cv2.boxPoints(rect), "white_panel_rect", image_area, width, height)

    if not candidates:
        return None

    scored = [
        (score_refinement_quad(quad, method, edges, coarse, target), quad, method)
        for quad, method in candidates
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_quad, best_method = scored[0]

    if best_method == "docufcn_initial":
        return None

    initial_score = max((score for score, _, method in scored if method == "docufcn_initial"), default=-999.0)
    best_area_ratio = quad_area(best_quad) / float(width * height)
    coarse_area_ratio = quad_area(coarse) / float(width * height)
    if config.focus_point is None and coarse_area_ratio > 0.45 and best_area_ratio < 0.10:
        return None
    required_margin = -0.18 if best_area_ratio >= 0.16 else 0.12
    if best_score < initial_score + required_margin:
        return None

    return BoundaryRefinement(
        quad=order_points(best_quad / scale),
        method=best_method,
        score=round(float(best_score), 4),
        candidate_count=len(candidates),
    )


def component_mask_at_point(mask: np.ndarray, point: tuple[int, int]) -> np.ndarray | None:
    height, width = mask.shape[:2]
    x, y = point
    if x < 0 or y < 0 or x >= width or y >= height or mask[y, x] == 0:
        return None

    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    label = int(labels[y, x])
    if label <= 0 or label >= labels_count:
        return None
    area = int(stats[label, cv2.CC_STAT_AREA])
    image_area = height * width
    if area < image_area * 0.012 or area > image_area * 0.82:
        return None
    return np.where(labels == label, 255, 0).astype(np.uint8)


def add_mask_component_candidates(
    candidates: list[tuple[np.ndarray, str]],
    mask: np.ndarray,
    point: tuple[int, int],
    method: str,
    image_area: float,
    width: int,
    height: int,
) -> None:
    component = component_mask_at_point(mask, point)
    if component is None:
        return

    component = cv2.morphologyEx(component, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17)), iterations=2)
    component = cv2.morphologyEx(component, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
    contours = cv2.findContours(component.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours[0] if len(contours) == 2 else contours[1]
    if not contours:
        return

    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < image_area * 0.012:
        return
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return

    for epsilon_ratio in (0.012, 0.018, 0.026, 0.038, 0.052, 0.075):
        approx = cv2.approxPolyDP(contour, epsilon_ratio * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            add_quad_candidate(candidates, approx, f"{method}_quad", image_area, width, height)
            break

    rect = cv2.minAreaRect(contour)
    rect_width, rect_height = rect[1]
    fill = area / float(max(1.0, rect_width * rect_height))
    if min(rect_width, rect_height) > 45 and fill > 0.22:
        add_quad_candidate(candidates, cv2.boxPoints(rect), f"{method}_rect", image_area, width, height)


def find_focus_seed_candidates(image: np.ndarray, config: ScannerConfig) -> list[BoundaryRefinement]:
    if config.focus_point is None:
        return []

    work, scale = resize_keep_aspect(image, config.refine_resize_width)
    if scale <= 0:
        return []

    height, width = work.shape[:2]
    focus_x = int(round(config.focus_point[0] * scale))
    focus_y = int(round(config.focus_point[1] * scale))
    if focus_x < 0 or focus_y < 0 or focus_x >= width or focus_y >= height:
        return []

    image_area = float(width * height)
    focus_point = (focus_x, focus_y)
    candidates: list[tuple[np.ndarray, str]] = []

    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    x1, x2 = max(0, focus_x - 8), min(width, focus_x + 9)
    y1, y2 = max(0, focus_y - 8), min(height, focus_y + 9)
    local_lab = lab[y1:y2, x1:x2].reshape(-1, 3)
    seed_lab = np.median(local_lab, axis=0).astype("float32") if local_lab.size else lab[focus_y, focus_x].astype("float32")
    lab_distance = np.linalg.norm(lab.astype("float32") - seed_lab, axis=2)

    for threshold in (16, 24, 34, 48):
        color_mask = np.where(lab_distance <= threshold, 255, 0).astype(np.uint8)
        add_mask_component_candidates(candidates, color_mask, focus_point, "focus_color", image_area, width, height)

    bright_masks = [
        np.where((value > 115) & (saturation < 125), 255, 0).astype(np.uint8),
        np.where((value > 138) & (saturation < 72), 255, 0).astype(np.uint8),
        np.where((value > 80) & (saturation < 75), 255, 0).astype(np.uint8),
    ]
    for index, bright_mask in enumerate(bright_masks, start=1):
        add_mask_component_candidates(candidates, bright_mask, focus_point, f"focus_bright_{index}", image_area, width, height)

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 45, 150)
    for kernel_size in (5, 9, 15, 23):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours = cv2.findContours(closed.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = contours[0] if len(contours) == 2 else contours[1]
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:80]
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < image_area * 0.02 or area > image_area * 0.82:
                continue
            if cv2.pointPolygonTest(contour.astype("float32"), focus_point, False) < 0:
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            for epsilon_ratio in (0.012, 0.018, 0.026, 0.038, 0.052):
                approx = cv2.approxPolyDP(contour, epsilon_ratio * perimeter, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    add_quad_candidate(candidates, approx, "focus_edge_quad", image_area, width, height)
                    break
            rect = cv2.minAreaRect(contour)
            rect_width, rect_height = rect[1]
            if min(rect_width, rect_height) > 45:
                add_quad_candidate(candidates, cv2.boxPoints(rect), "focus_edge_rect", image_area, width, height)

    if not candidates:
        return []

    scored = []
    target = np.array([focus_x, focus_y], dtype="float32")
    for quad, method in candidates:
        score = score_refinement_quad(quad, method, edges, quad, target)
        if cv2.pointPolygonTest(quad.reshape(-1, 1, 2).astype("float32"), focus_point, False) < 0:
            score -= 3.0
        scored.append((score, quad, method))
    scored.sort(key=lambda item: item[0], reverse=True)

    results: list[BoundaryRefinement] = []
    for score, quad, method in scored[:6]:
        results.append(
            BoundaryRefinement(
                quad=order_points(quad / scale),
                method=method,
                score=round(float(score), 4),
                candidate_count=len(candidates),
            )
        )
    return results


def fit_line_standard(points: np.ndarray) -> tuple[float, float, float] | None:
    if points.shape[0] < 18:
        return None
    line = cv2.fitLine(points.astype("float32"), cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(-1)
    vx, vy, x0, y0 = (float(value) for value in line)
    norm = float(np.hypot(vx, vy))
    if norm <= 1e-6:
        return None
    vx /= norm
    vy /= norm
    a = -vy
    b = vx
    c = vy * x0 - vx * y0
    line_norm = float(np.hypot(a, b))
    if line_norm <= 1e-6:
        return None
    return a / line_norm, b / line_norm, c / line_norm


def intersect_lines(line_a: tuple[float, float, float], line_b: tuple[float, float, float]) -> np.ndarray | None:
    a1, b1, c1 = line_a
    a2, b2, c2 = line_b
    determinant = a1 * b2 - a2 * b1
    if abs(determinant) < 1e-5:
        return None
    x = (b1 * c2 - b2 * c1) / determinant
    y = (c1 * a2 - c2 * a1) / determinant
    if not np.isfinite(x) or not np.isfinite(y):
        return None
    return np.array([x, y], dtype="float32")


def edge_points_near_segment(edge_map: np.ndarray, start: np.ndarray, end: np.ndarray, band: float) -> np.ndarray:
    height, width = edge_map.shape[:2]
    x_min = max(0, int(np.floor(min(start[0], end[0]) - band * 2)))
    x_max = min(width, int(np.ceil(max(start[0], end[0]) + band * 2 + 1)))
    y_min = max(0, int(np.floor(min(start[1], end[1]) - band * 2)))
    y_max = min(height, int(np.ceil(max(start[1], end[1]) + band * 2 + 1)))
    if x_min >= x_max or y_min >= y_max:
        return np.empty((0, 2), dtype="float32")

    ys, xs = np.where(edge_map[y_min:y_max, x_min:x_max] > 0)
    if xs.size == 0:
        return np.empty((0, 2), dtype="float32")

    points = np.column_stack((xs + x_min, ys + y_min)).astype("float32")
    vector = (end - start).astype("float32")
    length = float(np.linalg.norm(vector))
    if length <= 1:
        return np.empty((0, 2), dtype="float32")
    unit = vector / length
    relative = points - start
    projection = relative @ unit
    cross_distance = np.abs(relative[:, 0] * unit[1] - relative[:, 1] * unit[0])
    selected = (projection >= -band * 1.5) & (projection <= length + band * 1.5) & (cross_distance <= band)
    return points[selected]


def snap_quad_to_edges(image: np.ndarray, quad: np.ndarray, config: ScannerConfig) -> BoundaryRefinement | None:
    if not config.snap_edges:
        return None

    work, scale = resize_keep_aspect(image, config.refine_resize_width)
    if scale <= 0:
        return None

    height, width = work.shape[:2]
    original = order_points(quad * scale)
    image_area = float(width * height)
    original_area = quad_area(original)
    if original_area <= image_area * 0.025:
        return None

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [original.astype(np.int32)], 255)
    dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    mask = cv2.dilate(mask, dilate, iterations=1)
    edges = make_refinement_edges(work, mask)

    diagonal = float(np.hypot(width, height))
    band = max(10.0, min(28.0, diagonal * 0.008))
    lines: list[tuple[float, float, float]] = []
    support_counts = []
    for start, end in zip(original, np.roll(original, -1, axis=0)):
        points = edge_points_near_segment(edges, start, end, band)
        support_counts.append(int(points.shape[0]))
        if points.shape[0] > 800:
            step = max(1, points.shape[0] // 800)
            points = points[::step]
        line = fit_line_standard(points)
        if line is None:
            return None
        lines.append(line)

    snapped_points = []
    for previous_line, current_line in zip([lines[-1], *lines[:-1]], lines):
        point = intersect_lines(previous_line, current_line)
        if point is None:
            return None
        snapped_points.append(point)
    snapped = order_points(np.array(snapped_points, dtype="float32"))

    if np.any(snapped[:, 0] < -width * 0.025) or np.any(snapped[:, 0] > width * 1.025):
        return None
    if np.any(snapped[:, 1] < -height * 0.025) or np.any(snapped[:, 1] > height * 1.025):
        return None
    snapped[:, 0] = np.clip(snapped[:, 0], 0, width - 1)
    snapped[:, 1] = np.clip(snapped[:, 1], 0, height - 1)

    snapped_area = quad_area(snapped)
    area_ratio = snapped_area / max(1.0, original_area)
    if area_ratio < 0.72 or area_ratio > 1.28:
        return None

    corner_shift = float(np.mean(np.linalg.norm(snapped - original, axis=1)))
    if corner_shift > diagonal * 0.06:
        return None

    original_support = edge_support(edges, original, radius=4)
    snapped_support = edge_support(edges, snapped, radius=4)
    if snapped_support < original_support + 0.025:
        return None

    score = (
        snapped_support * 6.0
        + min(1.0, min(support_counts) / 80.0)
        - abs(1.0 - area_ratio) * 1.4
        - corner_shift / max(1.0, diagonal) * 3.0
    )
    return BoundaryRefinement(
        quad=order_points(snapped / scale),
        method="edge_snap_lines",
        score=round(float(score), 4),
        candidate_count=4,
    )


def four_point_transform(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    rect = order_points(points)
    tl, tr, br, bl = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(1, int(round(max(width_a, width_b))))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(1, int(round(max(height_a, height_b))))

    dst = np.array(
        [[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def enhance_scanned_image(warped: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    background = cv2.medianBlur(gray, 31)
    normalized = cv2.divide(gray, background, scale=255)
    sharpened = cv2.addWeighted(normalized, 1.35, cv2.GaussianBlur(normalized, (0, 0), 3), -0.35, 0)
    return cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        9,
    )


def draw_detection(
    image: np.ndarray,
    points: np.ndarray | None,
    found: bool,
    label: str | None = None,
    focus_point: tuple[float, float] | None = None,
) -> np.ndarray:
    output = image.copy()
    if points is None:
        label = label or "No reliable document boundary"
        color = (0, 0, 255)
    else:
        pts = points.reshape(4, 2).astype(int)
        color = (38, 178, 79) if found else (0, 165, 255)
        cv2.polylines(output, [pts], True, color, 4)
        for index, (x, y) in enumerate(pts, start=1):
            cv2.circle(output, (int(x), int(y)), 8, color, -1)
            cv2.putText(output, str(index), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        label = label or ("Document boundary detected" if found else "Fallback boundary")

    if focus_point is not None:
        focus_x, focus_y = (int(round(focus_point[0])), int(round(focus_point[1])))
        cv2.circle(output, (focus_x, focus_y), 11, (0, 0, 255), 3)
        cv2.circle(output, (focus_x, focus_y), 3, (0, 0, 255), -1)

    cv2.rectangle(output, (12, 12), (520, 54), (255, 255, 255), -1)
    cv2.putText(output, label, (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return output


def score_document_boundary(
    image: np.ndarray,
    edge_map: np.ndarray,
    scale: float,
    quad: np.ndarray,
    *,
    method: str,
    confidence: float | None,
    focus_point: tuple[float, float] | None,
) -> float:
    height, width = image.shape[:2]
    image_area = float(max(1, width * height))
    area_ratio = quad_area(quad) / image_area
    scaled_quad = order_points(quad * scale)

    edge = edge_support(edge_map, scaled_quad, radius=3)
    fill = rect_fill_ratio(quad)
    border = border_contact_ratio(quad, width, height)
    aspect = quad_aspect_ratio(quad)
    confidence_score = 0.0 if confidence is None else float(np.clip(confidence, 0.0, 1.0))

    if focus_point is None:
        target = np.array([width * 0.5, height * 0.5], dtype="float32")
    else:
        target = np.array([focus_point[0], focus_point[1]], dtype="float32")
    diagonal = float(np.hypot(width, height)) or 1.0
    center_distance = float(np.linalg.norm(quad_center(quad) - target))
    center_score = max(0.0, 1.0 - center_distance / (0.55 * diagonal))

    focus_bonus = 0.0
    if focus_point is not None:
        contains_focus = cv2.pointPolygonTest(quad.reshape(-1, 1, 2).astype("float32"), tuple(target), False) >= 0
        focus_bonus = 1.8 if contains_focus else -1.2

    aspect_penalty = max(0.0, aspect - 4.5) * 0.35
    frame_penalty = 0.0
    if border >= 0.75:
        frame_penalty += 8.0
    elif border >= 0.50 and area_ratio > 0.30:
        frame_penalty += 4.5
    elif border >= 0.25 and area_ratio > 0.55:
        frame_penalty += 2.2

    method_bonus = 0.0
    if method == "focus_seed_candidate":
        method_bonus = 2.1
        if area_ratio < 0.18:
            method_bonus -= 4.2
        elif area_ratio < 0.24:
            method_bonus -= 1.2
    elif method == "opencv_contour_quad":
        method_bonus = 1.2
    elif method == "opencv_min_area_rect_fallback":
        method_bonus = -0.4
    elif method == "doc_ufcn_edge_refined":
        method_bonus = 0.65
    elif method == "doc_ufcn_polygon" and area_ratio > 0.55:
        method_bonus = -0.8

    return (
        edge * 3.0
        + fill * 0.9
        + area_score(area_ratio) * 1.85
        + center_score * 1.0
        + confidence_score * 1.1
        + min(area_ratio, 0.55) * 0.9
        + focus_bonus
        + method_bonus
        - border * 2.8
        - aspect_penalty
        - frame_penalty
    )


def make_boundary_candidate(
    image: np.ndarray,
    edge_map: np.ndarray,
    scale: float,
    quad: np.ndarray,
    *,
    method: str,
    detector: str,
    confidence: float | None = None,
    candidate_count: int | None = None,
    selection_reason: str | None = None,
    focus_point: tuple[float, float] | None = None,
    refinement: BoundaryRefinement | None = None,
) -> DocumentBoundaryCandidate:
    final_quad = order_points(quad)
    refinement_method = None
    refinement_score = None
    refinement_candidate_count = None
    if refinement is not None:
        final_quad = order_points(refinement.quad)
        refinement_method = refinement.method
        refinement_score = refinement.score
        refinement_candidate_count = refinement.candidate_count

    score = score_document_boundary(
        image,
        edge_map,
        scale,
        final_quad,
        method=method,
        confidence=confidence,
        focus_point=focus_point,
    )
    if refinement is not None:
        score += min(1.0, max(-1.0, refinement.score / 8.0)) * 0.7

    return DocumentBoundaryCandidate(
        quad=final_quad,
        method=method,
        detector=detector,
        confidence=confidence,
        candidate_count=candidate_count,
        selection_reason=selection_reason,
        refinement_method=refinement_method,
        refinement_score=refinement_score,
        refinement_candidate_count=refinement_candidate_count,
        score=round(float(score), 4),
    )


def append_boundary_candidate(
    candidates: list[DocumentBoundaryCandidate],
    image: np.ndarray,
    edge_map: np.ndarray,
    scale: float,
    config: ScannerConfig,
    quad: np.ndarray,
    *,
    method: str,
    detector: str,
    confidence: float | None = None,
    candidate_count: int | None = None,
    selection_reason: str | None = None,
    focus_point: tuple[float, float] | None = None,
    refinement: BoundaryRefinement | None = None,
) -> None:
    candidate = make_boundary_candidate(
        image,
        edge_map,
        scale,
        quad,
        method=method,
        detector=detector,
        confidence=confidence,
        candidate_count=candidate_count,
        selection_reason=selection_reason,
        focus_point=focus_point,
        refinement=refinement,
    )
    candidates.append(candidate)

    snapped = snap_quad_to_edges(image, candidate.quad, config)
    if snapped is None:
        return
    snap_reason = candidate.selection_reason or "edge_snap"
    if candidate.refinement_method:
        snap_reason = f"{snap_reason};snap_after={candidate.refinement_method}"
    candidates.append(
        make_boundary_candidate(
            image,
            edge_map,
            scale,
            candidate.quad,
            method=method,
            detector=detector,
            confidence=confidence,
            candidate_count=candidate_count,
            selection_reason=snap_reason,
            focus_point=focus_point,
            refinement=snapped,
        )
    )


def select_best_boundary(candidates: list[DocumentBoundaryCandidate]) -> DocumentBoundaryCandidate | None:
    if not candidates:
        return None
    return max(candidates, key=lambda candidate: candidate.score)


def process_image(image: np.ndarray, config: ScannerConfig | None = None) -> ScanResult:
    config = config or ScannerConfig()
    resized, scale = resize_keep_aspect(image, config.resize_width)
    edge_map, _ = preprocess_for_edges(resized, config)

    detector_error: str | None = None
    boundary_candidates: list[DocumentBoundaryCandidate] = []

    if config.focus_point is not None:
        for focus_candidate in find_focus_seed_candidates(image, config):
            append_boundary_candidate(
                boundary_candidates,
                image,
                edge_map,
                scale,
                config,
                focus_candidate.quad,
                method="focus_seed_candidate",
                detector="focus_seed",
                candidate_count=focus_candidate.candidate_count,
                selection_reason=f"{focus_candidate.method};seed_score={focus_candidate.score}",
                focus_point=config.focus_point,
                refinement=focus_candidate,
            )

    if config.detector in {"auto", "opencv"}:
        opencv_quad, opencv_method = find_document_quad(edge_map, config)
        if opencv_quad is not None:
            original_quad = opencv_quad / scale
            append_boundary_candidate(
                boundary_candidates,
                image,
                edge_map,
                scale,
                config,
                original_quad,
                method=f"opencv_{opencv_method}",
                detector="opencv",
                focus_point=config.focus_point,
            )
        elif config.detector == "opencv":
            scanned = enhance_scanned_image(image) if config.enhance_scan else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            return ScanResult(
                found=False,
                message="未检测到可靠的四边形文档边界，已返回原图增强结果。",
                method=opencv_method,
                detector="opencv",
                confidence=None,
                detector_error=None,
                candidate_count=None,
                selection_reason=None,
                focus_point=config.focus_point,
                refinement_method=None,
                refinement_score=None,
                refinement_candidate_count=None,
                original=image,
                edge_map=edge_map,
                detected=draw_detection(image, None, False, focus_point=config.focus_point),
                warped=image.copy(),
                scanned=scanned,
                contour_points=None,
                config=config,
            )

    if config.detector in {"auto", "docufcn"}:
        docufcn_result = detect_document_candidates_with_docufcn(
            image,
            min_confidence=config.docufcn_min_confidence,
            timeout_seconds=config.docufcn_timeout_seconds,
            focus_point=config.focus_point,
        )
        if isinstance(docufcn_result, list) and docufcn_result:
            focus_enabled = config.focus_point is not None
            docufcn_detector = "doc_ufcn_focus" if focus_enabled else "doc_ufcn"
            for index, detection in enumerate(docufcn_result):
                selection_reason = detection.selection_reason
                if len(docufcn_result) > 1:
                    selection_reason = f"{selection_reason}_candidate_{index + 1}"
                append_boundary_candidate(
                    boundary_candidates,
                    image,
                    edge_map,
                    scale,
                    config,
                    detection.quad,
                    method="doc_ufcn_polygon",
                    detector=docufcn_detector,
                    confidence=detection.confidence,
                    candidate_count=detection.candidate_count,
                    selection_reason=selection_reason,
                    focus_point=config.focus_point,
                )
                refinement = refine_quad_with_edges(image, detection.quad, config)
                if refinement is not None:
                    append_boundary_candidate(
                        boundary_candidates,
                        image,
                        edge_map,
                        scale,
                        config,
                        detection.quad,
                        method="doc_ufcn_edge_refined",
                        detector=docufcn_detector,
                        confidence=detection.confidence,
                        candidate_count=detection.candidate_count,
                        selection_reason=selection_reason,
                        focus_point=config.focus_point,
                        refinement=refinement,
                    )
        else:
            detector_error = docufcn_result.reason
            if config.detector == "docufcn":
                scanned = enhance_scanned_image(image) if config.enhance_scan else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                return ScanResult(
                    found=False,
                    message="Doc-UFCN 未检测到可靠文档主体，已返回原图增强结果。",
                    method="doc_ufcn_failed",
                    detector="doc_ufcn",
                    confidence=None,
                    detector_error=detector_error,
                    candidate_count=None,
                    selection_reason=None,
                    focus_point=config.focus_point,
                    refinement_method=None,
                    refinement_score=None,
                    refinement_candidate_count=None,
                    original=image,
                    edge_map=edge_map,
                    detected=draw_detection(image, None, False, "Doc-UFCN boundary unavailable", config.focus_point),
                    warped=image.copy(),
                    scanned=scanned,
                    contour_points=None,
                    config=config,
                )

    best = select_best_boundary(boundary_candidates)
    if best is not None:
        warped = four_point_transform(image, best.quad)
        scanned = enhance_scanned_image(warped) if config.enhance_scan else cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        is_refined = best.method == "doc_ufcn_edge_refined"
        is_auto_docufcn = config.detector == "auto" and best.detector.startswith("doc_ufcn")
        if best.detector == "focus_seed":
            message = "聚焦点强约束候选经通用评分后完成透视矫正。"
            label = "Focus seed boundary"
        elif is_refined:
            message = "Doc-UFCN 候选经通用评分与边缘精修后完成透视矫正。"
            label = "Doc-UFCN candidate refined"
        elif best.detector.startswith("doc_ufcn"):
            message = "Doc-UFCN 候选经通用评分后完成透视矫正。"
            label = "Doc-UFCN candidate boundary"
        elif best.method == "opencv_contour_quad":
            message = "OpenCV 检测到文档边界并完成透视矫正。"
            label = "OpenCV document boundary"
        else:
            message = "OpenCV 使用最小外接矩形作为备选边界并完成透视矫正。"
            label = "OpenCV fallback boundary"

        return ScanResult(
            found=best.method != "opencv_min_area_rect_fallback",
            message=message,
            method=best.method,
            detector="auto_doc_ufcn" if is_auto_docufcn else best.detector,
            confidence=best.confidence,
            detector_error=detector_error,
            candidate_count=best.candidate_count,
            selection_reason=f"{best.selection_reason};score={best.score}" if best.selection_reason else f"score={best.score}",
            focus_point=config.focus_point,
            refinement_method=best.refinement_method,
            refinement_score=best.refinement_score,
            refinement_candidate_count=best.refinement_candidate_count,
            original=image,
            edge_map=edge_map,
            detected=draw_detection(
                image,
                best.quad,
                best.method != "opencv_min_area_rect_fallback",
                label,
                config.focus_point,
            ),
            warped=warped,
            scanned=scanned,
            contour_points=best.quad.round(2).tolist(),
            config=config,
        )

    quad, method = find_document_quad(edge_map, config)

    if quad is None:
        scanned = enhance_scanned_image(image) if config.enhance_scan else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return ScanResult(
            found=False,
            message="未检测到可靠的四边形文档边界，已返回原图增强结果。",
            method=method,
            detector="opencv_fallback" if detector_error else "opencv",
            confidence=None,
            detector_error=detector_error,
            candidate_count=None,
            selection_reason=None,
            focus_point=config.focus_point,
            refinement_method=None,
            refinement_score=None,
            refinement_candidate_count=None,
            original=image,
            edge_map=edge_map,
            detected=draw_detection(image, None, False, focus_point=config.focus_point),
            warped=image.copy(),
            scanned=scanned,
            contour_points=None,
            config=config,
        )

    original_quad = quad / scale
    warped = four_point_transform(image, original_quad)
    scanned = enhance_scanned_image(warped) if config.enhance_scan else cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    is_strong = method == "contour_quad"
    return ScanResult(
        found=is_strong,
        message="检测到文档边界并完成透视矫正。" if is_strong else "使用最小外接矩形作为备选边界并完成透视矫正。",
        method=method,
        detector="opencv_fallback" if detector_error else "opencv",
        confidence=None,
        detector_error=detector_error,
        candidate_count=None,
        selection_reason=None,
        focus_point=config.focus_point,
        refinement_method=None,
        refinement_score=None,
        refinement_candidate_count=None,
        original=image,
        edge_map=edge_map,
        detected=draw_detection(image, original_quad, is_strong, focus_point=config.focus_point),
        warped=warped,
        scanned=scanned,
        contour_points=original_quad.round(2).tolist(),
        config=config,
    )


def save_scan_result(result: ScanResult, output_dir: Path | str, stem: str) -> dict[str, str | bool | None]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "original": output_dir / f"{stem}_00_original.jpg",
        "edges": output_dir / f"{stem}_01_edges.jpg",
        "detected": output_dir / f"{stem}_02_detected.jpg",
        "warped": output_dir / f"{stem}_03_warped.jpg",
        "scanned": output_dir / f"{stem}_04_scanned.jpg",
    }
    cv2.imwrite(str(paths["original"]), result.original)
    cv2.imwrite(str(paths["edges"]), result.edge_map)
    cv2.imwrite(str(paths["detected"]), result.detected)
    cv2.imwrite(str(paths["warped"]), result.warped)
    cv2.imwrite(str(paths["scanned"]), result.scanned)

    metadata = {
        "found": result.found,
        "message": result.message,
        "method": result.method,
        "detector": result.detector,
        "confidence": result.confidence,
        "detector_error": result.detector_error,
        "candidate_count": result.candidate_count,
        "selection_reason": result.selection_reason,
        "focus_point": result.focus_point,
        "refinement_method": result.refinement_method,
        "refinement_score": result.refinement_score,
        "refinement_candidate_count": result.refinement_candidate_count,
        "contour_points": result.contour_points,
        "config": asdict(result.config),
        "outputs": {key: str(path) for key, path in paths.items()},
    }
    metadata_path = output_dir / f"{stem}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata["metadata"] = str(metadata_path)
    return metadata


def iter_images(input_dir: Path, limit: int | None = None, sample_step: int = 1) -> Iterable[Path]:
    paths = sorted(path for path in input_dir.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)
    selected = paths[:: max(1, sample_step)]
    if limit is not None:
        selected = selected[:limit]
    return selected


def config_from_args(args: argparse.Namespace) -> ScannerConfig:
    return ScannerConfig(
        detector=args.detector,
        resize_width=args.resize_width,
        canny_low=args.canny_low,
        canny_high=args.canny_high,
        morph_kernel=args.morph_kernel,
        min_area_ratio=args.min_area_ratio,
        enhance_scan=not args.no_enhance,
        use_fallback_rect=not args.no_fallback,
        docufcn_min_confidence=args.docufcn_min_confidence,
        docufcn_timeout_seconds=args.docufcn_timeout,
        focus_point=None if args.focus_x is None or args.focus_y is None else (args.focus_x, args.focus_y),
        refine_docufcn_edges=not args.no_refine_docufcn,
        refine_resize_width=args.refine_resize_width,
        snap_edges=not args.no_snap_edges,
    )


def run_single(args: argparse.Namespace) -> None:
    image_path = Path(args.image)
    result = process_image(read_image(image_path), config_from_args(args))
    metadata = save_scan_result(result, args.output_dir, image_path.stem)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


def run_batch(args: argparse.Namespace) -> None:
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    image_paths = list(iter_images(input_dir, args.limit, args.sample_step))
    if not image_paths:
        raise SystemExit(f"No images found under {input_dir}")

    config = config_from_args(args)
    records = []
    success_count = 0
    for image_path in tqdm(image_paths, desc="Processing images"):
        relative = image_path.relative_to(input_dir)
        stem = "__".join(relative.with_suffix("").parts)
        try:
            result = process_image(read_image(image_path), config)
            record = save_scan_result(result, output_dir, stem)
            record["input"] = str(image_path)
            success_count += int(result.found)
        except Exception as exc:
            record = {"input": str(image_path), "found": False, "error": str(exc)}
        records.append(record)

    summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "total": len(records),
        "strong_detections": success_count,
        "weak_or_failed": len(records) - success_count,
        "records": records,
    }
    summary_path = output_dir / "batch_summary.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"} | {"summary": str(summary_path)}, ensure_ascii=False, indent=2))


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--detector",
        choices=("auto", "docufcn", "opencv"),
        default="opencv",
        help="Boundary detector: adaptive auto, Doc-UFCN candidate scoring, or OpenCV only.",
    )
    parser.add_argument("--resize-width", type=int, default=900, help="Resize width used for contour detection.")
    parser.add_argument("--canny-low", type=int, default=50, help="Lower Canny threshold.")
    parser.add_argument("--canny-high", type=int, default=150, help="Upper Canny threshold.")
    parser.add_argument("--morph-kernel", type=int, default=5, help="Morphological kernel size.")
    parser.add_argument("--min-area-ratio", type=float, default=0.08, help="Minimum contour area ratio.")
    parser.add_argument("--no-enhance", action="store_true", help="Disable binary scan enhancement.")
    parser.add_argument("--no-fallback", action="store_true", help="Disable min-area-rectangle fallback.")
    parser.add_argument("--docufcn-min-confidence", type=float, default=0.50, help="Minimum Doc-UFCN confidence.")
    parser.add_argument("--docufcn-timeout", type=int, default=60, help="Doc-UFCN subprocess timeout in seconds.")
    parser.add_argument("--focus-x", type=float, default=None, help="Optional focus point X coordinate in original image pixels.")
    parser.add_argument("--focus-y", type=float, default=None, help="Optional focus point Y coordinate in original image pixels.")
    parser.add_argument("--no-refine-docufcn", action="store_true", help="Disable automatic edge refinement after Doc-UFCN detection.")
    parser.add_argument("--refine-resize-width", type=int, default=1400, help="Resize width used by Doc-UFCN edge refinement.")
    parser.add_argument("--no-snap-edges", action="store_true", help="Disable line-based edge snapping and corner refinement.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OpenCV document scanner and perspective correction tool.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    single = subparsers.add_parser("single", help="Process one image.")
    single.add_argument("image", help="Input image path.")
    single.add_argument("--output-dir", default="outputs/single", help="Directory for result images.")
    add_common_args(single)
    single.set_defaults(func=run_single)

    batch = subparsers.add_parser("batch", help="Process images under a directory.")
    batch.add_argument("input_dir", help="Directory containing input images.")
    batch.add_argument("--output-dir", default="outputs/batch", help="Directory for result images.")
    batch.add_argument("--limit", type=int, default=50, help="Maximum number of images to process.")
    batch.add_argument("--sample-step", type=int, default=1, help="Use every Nth image after sorting.")
    add_common_args(batch)
    batch.set_defaults(func=run_batch)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

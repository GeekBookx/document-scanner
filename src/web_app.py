from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from src.document_scanner import ScannerConfig, process_image, read_image


BASE_DIR = Path(__file__).resolve().parents[1]
STATIC_DIR = BASE_DIR / "web_static"
SERVER_IMAGE_DIR = BASE_DIR / "data" / "server_images"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
MAX_IMAGE_PIXELS = 12_000_000
MAX_IMAGE_SIDE = 6000
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


async def send_json_error(send, status_code: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class BodySizeLimitMiddleware:
    def __init__(self, app, max_body_size: int, paths: set[str]) -> None:
        self.app = app
        self.max_body_size = max_body_size
        self.paths = paths

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("path") not in self.paths:
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                request_size = int(content_length)
            except ValueError:
                await send_json_error(send, 400, "Invalid Content-Length header.")
                return
            if request_size > self.max_body_size:
                await send_json_error(send, 413, "Image is larger than 15 MB.")
                return

        body_parts = []
        received = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_size:
                    await send_json_error(send, 413, "Image is larger than 15 MB.")
                    return
                body_parts.append(message.get("body", b""))
                if not message.get("more_body", False):
                    break

        body = b"".join(body_parts)
        replayed = False

        async def replay_receive():
            nonlocal replayed
            if replayed:
                return {"type": "http.request", "body": b"", "more_body": False}
            replayed = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, replay_receive, send)


app = FastAPI(title="Document Scanner Demo")
app.add_middleware(BodySizeLimitMiddleware, max_body_size=MAX_UPLOAD_BYTES, paths={"/api/scan"})
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


async def read_upload_limited(file: UploadFile) -> bytes:
    chunks = []
    total = 0
    while True:
        chunk = await file.read(UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image is larger than 15 MB.")
        chunks.append(chunk)
    return b"".join(chunks)


def decode_upload(data: bytes) -> np.ndarray:
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 15 MB.")
    try:
        with Image.open(BytesIO(data)) as image_info:
            width, height = image_info.size
    except Image.DecompressionBombError:
        raise HTTPException(status_code=413, detail="Image dimensions are too large.")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")
    except OSError:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")
    if width * height > MAX_IMAGE_PIXELS or max(width, height) > MAX_IMAGE_SIDE:
        raise HTTPException(status_code=413, detail="Image dimensions are too large.")

    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")
    decoded_height, decoded_width = image.shape[:2]
    if decoded_width * decoded_height > MAX_IMAGE_PIXELS or max(decoded_width, decoded_height) > MAX_IMAGE_SIDE:
        raise HTTPException(status_code=413, detail="Image dimensions are too large.")
    return image


def image_to_data_url(image: np.ndarray, quality: int = 90) -> str:
    if image.ndim == 2:
        encode_image = image
    else:
        encode_image = image
    ok, buffer = cv2.imencode(".jpg", encode_image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode result image.")
    payload = base64.b64encode(buffer).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


def build_config(
    canny_low: int,
    canny_high: int,
    resize_width: int,
    morph_kernel: int,
    enhance_scan: bool,
    detector: str,
    focus_x: float | None = None,
    focus_y: float | None = None,
) -> ScannerConfig:
    if canny_low < 0 or canny_high < 0 or canny_low >= canny_high:
        raise HTTPException(status_code=400, detail="Canny thresholds must satisfy 0 <= low < high.")
    if resize_width < 300 or resize_width > 1800:
        raise HTTPException(status_code=400, detail="Resize width must be between 300 and 1800.")
    if morph_kernel < 1 or morph_kernel > 31:
        raise HTTPException(status_code=400, detail="Morph kernel must be between 1 and 31.")
    if detector not in {"auto", "docufcn", "opencv"}:
        raise HTTPException(status_code=400, detail="Detector must be auto, docufcn, or opencv.")
    if (focus_x is None) != (focus_y is None):
        raise HTTPException(status_code=400, detail="Focus point requires both focus_x and focus_y.")
    focus_point = None
    if focus_x is not None and focus_y is not None:
        if not np.isfinite(focus_x) or not np.isfinite(focus_y):
            raise HTTPException(status_code=400, detail="Focus point must be finite.")
        focus_point = (float(focus_x), float(focus_y))

    return ScannerConfig(
        detector=detector,
        resize_width=resize_width,
        canny_low=canny_low,
        canny_high=canny_high,
        morph_kernel=morph_kernel,
        enhance_scan=enhance_scan,
        focus_point=focus_point,
    )


def scan_response(image: np.ndarray, config: ScannerConfig) -> dict:
    if config.focus_point is not None:
        height, width = image.shape[:2]
        focus_x, focus_y = config.focus_point
        if focus_x < 0 or focus_y < 0 or focus_x >= width or focus_y >= height:
            raise HTTPException(status_code=400, detail="Focus point is outside the image.")

    result = process_image(image, config)
    return {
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
        "images": {
            "original": image_to_data_url(result.original),
            "detected": image_to_data_url(result.detected),
            "warped": image_to_data_url(result.warped),
            "scanned": image_to_data_url(result.scanned),
            "edges": image_to_data_url(result.edge_map),
        },
    }


def scan_upload_bytes(data: bytes, config: ScannerConfig) -> dict:
    image = decode_upload(data)
    return scan_response(image, config)


def list_server_images() -> list[Path]:
    if not SERVER_IMAGE_DIR.exists():
        return []
    return sorted(path for path in SERVER_IMAGE_DIR.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)


def resolve_server_image(image_id: str) -> Path:
    if not image_id or image_id.startswith("/") or ".." in Path(image_id).parts:
        raise HTTPException(status_code=400, detail="Invalid server image id.")
    root = SERVER_IMAGE_DIR.resolve()
    image_path = (SERVER_IMAGE_DIR / image_id).resolve()
    if root != image_path and root not in image_path.parents:
        raise HTTPException(status_code=400, detail="Invalid server image id.")
    if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Server image not found.")
    return image_path


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/dataset/images")
def dataset_images() -> dict:
    images = []
    for path in list_server_images():
        relative = path.relative_to(SERVER_IMAGE_DIR).as_posix()
        group = path.parent.relative_to(SERVER_IMAGE_DIR).as_posix()
        images.append(
            {
                "id": relative,
                "name": path.name,
                "group": "" if group == "." else group,
                "size_bytes": path.stat().st_size,
            }
        )
    return {"root": "data/server_images", "count": len(images), "images": images}


@app.get("/api/dataset/image")
def dataset_image(image_id: str) -> FileResponse:
    return FileResponse(resolve_server_image(image_id))


@app.post("/api/scan")
async def scan_image(
    file: UploadFile = File(...),
    canny_low: int = Form(50),
    canny_high: int = Form(150),
    resize_width: int = Form(900),
    morph_kernel: int = Form(5),
    enhance_scan: bool = Form(True),
    detector: str = Form("opencv"),
    focus_x: float | None = Form(None),
    focus_y: float | None = Form(None),
) -> dict:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image uploads are supported.")

    raw = await read_upload_limited(file)
    config = build_config(canny_low, canny_high, resize_width, morph_kernel, enhance_scan, detector, focus_x, focus_y)
    return await run_in_threadpool(scan_upload_bytes, raw, config)


@app.post("/api/scan-dataset")
def scan_dataset_image(
    image_id: str = Form(...),
    canny_low: int = Form(50),
    canny_high: int = Form(150),
    resize_width: int = Form(900),
    morph_kernel: int = Form(5),
    enhance_scan: bool = Form(True),
    detector: str = Form("opencv"),
    focus_x: float | None = Form(None),
    focus_y: float | None = Form(None),
) -> dict:
    image_path = resolve_server_image(image_id)
    config = build_config(canny_low, canny_high, resize_width, morph_kernel, enhance_scan, detector, focus_x, focus_y)
    response = scan_response(read_image(image_path), config)
    response["source"] = {"type": "server", "id": image_id}
    return response

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def create_demo_image(path: Path) -> None:
    canvas = np.full((900, 1200, 3), (62, 87, 95), dtype=np.uint8)
    noise = np.random.default_rng(7).normal(0, 9, canvas.shape).astype(np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    document = np.full((560, 760, 3), 245, dtype=np.uint8)
    cv2.rectangle(document, (40, 50), (720, 95), (35, 35, 35), 3)
    cv2.putText(document, "Campus Document Scan Test", (58, 82), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 40, 40), 2)
    for i in range(8):
        y = 150 + i * 42
        cv2.line(document, (60, y), (700 - (i % 3) * 80, y), (70, 70, 70), 2)
    cv2.rectangle(document, (520, 390), (690, 500), (120, 120, 120), 2)

    src = np.array([[0, 0], [759, 0], [759, 559], [0, 559]], dtype=np.float32)
    dst = np.array([[210, 130], [970, 70], [1035, 760], [135, 700]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(document, matrix, (1200, 900))
    mask = cv2.warpPerspective(np.full((560, 760), 255, dtype=np.uint8), matrix, (1200, 900))
    canvas[mask > 0] = warped[mask > 0]

    shadow = np.zeros((900, 1200), dtype=np.uint8)
    cv2.ellipse(shadow, (710, 460), (450, 260), -15, 0, 360, 90, -1)
    shadow = cv2.GaussianBlur(shadow, (121, 121), 0)
    canvas = cv2.subtract(canvas, cv2.merge([shadow // 3, shadow // 3, shadow // 3]))

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create one synthetic document image for smoke testing.")
    parser.add_argument("--output", default="data/samples/demo_document.jpg")
    args = parser.parse_args()
    create_demo_image(Path(args.output))
    print(f"Created: {args.output}")


if __name__ == "__main__":
    main()

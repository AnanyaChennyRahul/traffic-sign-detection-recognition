"""Utility helpers for image IO, drawing, and path handling."""

from pathlib import Path
from typing import Iterable, List, Tuple
import cv2

BBox = Tuple[int, int, int, int]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_image(image_path: Path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return image


def save_image(path: Path, image) -> None:
    ensure_dir(path.parent)
    cv2.imwrite(str(path), image)


def draw_boxes(image, boxes: Iterable[BBox], labels: Iterable[str]):
    output = image.copy()
    for (x1, y1, x2, y2), label in zip(boxes, labels):
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(output, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return output


def list_images(folder: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png"}
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in exts])

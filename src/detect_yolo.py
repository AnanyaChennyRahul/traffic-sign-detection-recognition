"""YOLO detection wrapper.

Usage:
python src/detect_yolo.py --images samples/images --out results/detection_examples
python src/detect_yolo.py --images samples/images --weights /path/to/best.pt --out results/detection_examples
"""

import argparse
from pathlib import Path
from typing import List, Tuple

from utils import load_image, save_image, draw_boxes, list_images


def fallback_detect(image) -> List[Tuple[int, int, int, int]]:
    h, w = image.shape[:2]
    return [(int(0.1 * w), int(0.1 * h), int(0.9 * w), int(0.9 * h))]


def yolo_detect(image_path: Path, weights: Path):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    results = model(str(image_path), verbose=False)
    boxes = []
    labels = []
    for r in results:
        for b in r.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            cls_idx = int(b.cls[0].item())
            conf = float(b.conf[0].item())
            name = r.names.get(cls_idx, f"class_{cls_idx}")
            boxes.append((x1, y1, x2, y2))
            labels.append(f"{name} {conf:.2f}")
    return boxes, labels


def run(images_dir: Path, out_dir: Path, weights: Path | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    for image_path in list_images(images_dir):
        image = load_image(image_path)

        if weights and weights.exists():
            boxes, labels = yolo_detect(image_path, weights)
            if not boxes:
                boxes = fallback_detect(image)
                labels = ["fallback_region"]
        else:
            boxes = fallback_detect(image)
            labels = ["fallback_region"]

        vis = draw_boxes(image, boxes, labels)
        save_image(out_dir / image_path.name, vis)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, default=Path("samples/images"))
    parser.add_argument("--out", type=Path, default=Path("results/detection_examples"))
    parser.add_argument("--weights", type=Path, default=None)
    args = parser.parse_args()
    run(args.images, args.out, args.weights)

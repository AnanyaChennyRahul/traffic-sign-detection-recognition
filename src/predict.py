"""Combined detection + recognition demo.

If no model artifacts are passed, this script still runs in demo mode
and writes visualization outputs for sample images.
"""

import argparse
from pathlib import Path
import cv2

from detect_yolo import run as run_detector
from utils import list_images, load_image, save_image


def classify_crop(crop):
    # Simple heuristic placeholder for public demo when classifier weights are not shipped.
    h, w = crop.shape[:2]
    if h == 0 or w == 0:
        return "unknown"
    mean_color = crop.mean(axis=(0, 1))
    if mean_color[2] > mean_color[1] and mean_color[2] > mean_color[0]:
        return "likely_warning_or_prohibition"
    return "likely_regulatory"


def pipeline(images_dir: Path, out_dir: Path):
    run_detector(images_dir, out_dir, weights=None)

    tagged_dir = out_dir / "pipeline_tagged"
    tagged_dir.mkdir(parents=True, exist_ok=True)

    for image_path in list_images(images_dir):
        img = load_image(image_path)
        h, w = img.shape[:2]
        x1, y1, x2, y2 = int(0.1 * w), int(0.1 * h), int(0.9 * w), int(0.9 * h)
        crop = img[y1:y2, x1:x2]
        label = classify_crop(crop)
        vis = img.copy()
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(vis, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        save_image(tagged_dir / image_path.name, vis)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, default=Path("samples/images"))
    parser.add_argument("--out", type=Path, default=Path("results/detection_examples"))
    args = parser.parse_args()
    pipeline(args.images, args.out)

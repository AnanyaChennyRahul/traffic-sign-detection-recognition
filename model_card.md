# Model Card: Traffic Sign Detection and Recognition

## Project Overview
This project combines traffic sign detection and recognition in a two-stage pipeline:
- Detector: YOLO-based region localization
- Classifier: CNN-based sign-category recognition

## Intended Use
- Portfolio demonstration of end-to-end CV/ML system design
- Academic and interview discussion on detection + classification integration
- Educational reference for building modular inference pipelines

## Dataset Summary
- The complete project used traffic sign image data plus custom manually annotated samples.
- Public repo includes only a small demonstration subset under `samples/`.

## Annotation Details
- Manual annotations were created in YOLO label format (`class x_center y_center width height`).
- Annotation effort focused on realistic test images with varied sign scales and contexts.

## Models Trained
- CNN variants for classification (including custom CNN and transfer-learning style setups)
- YOLO detector variants for localization
- Combined YOLO + CNN inference pipeline

## Evaluation Metrics
Typical evaluation includes:
- Detection: Precision, Recall, mAP@50, mAP@50-95
- Classification: Accuracy, confusion matrix, per-class behavior

Public repository includes representative result visuals in `results/`.

## Limitations
- Full artifacts are intentionally not released publicly.
- Public demo mode may run with fallback logic when private weights are unavailable.
- Performance in this portfolio package is not intended to replace full experimental results.

## Ethical and Safety Considerations
- This project is for research/portfolio usage and not safety-certified deployment.
- Real-world deployment should include robustness testing across weather, camera quality, adversarial cases, and domain shift.
- Human oversight is required for safety-critical systems.

## Artifacts Not Publicly Released
- Full manually annotated dataset
- Full trained model weights/checkpoints
- Raw experiment runs/logs and intermediate training outputs

These artifacts can be shared selectively for academic review, interview evaluation, or collaboration discussions.

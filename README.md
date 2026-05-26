# Traffic Sign Detection and Recognition

A hybrid computer vision project that detects traffic signs in road scenes and recognizes their categories using a two-stage pipeline (YOLO for detection + CNN for classification).

## Summary
This project was built as a full end-to-end workflow for traffic sign understanding: data preparation, model training, evaluation, and inference. It combines object detection and image classification to produce interpretable sign-level predictions.

## Problem Statement
Autonomous and assisted-driving systems need reliable traffic sign perception under varied lighting, distance, angle, and background clutter. The project goal is to detect traffic signs in images and classify them accurately enough for downstream decision support.

## Dataset
- Primary work used traffic sign data and custom annotations.
- A subset of test images was manually annotated in YOLO format to evaluate real-world-like samples.
- This public repository includes only a small demonstration sample (`samples/`) to show format and usage.

## Pipeline
1. CNN-based traffic sign recognition
- Train/evaluate classifier models on cropped sign images.
- Compare architecture variants and report classification metrics.

2. YOLO-based traffic sign detection
- Detect sign regions in full scene images.
- Export bounding boxes for downstream recognition.

3. Combined detection + recognition pipeline
- Detect sign ROI with YOLO.
- Classify cropped region with CNN.
- Return final sign-level output with visualization.

## Tech Stack
- Python
- OpenCV
- PyTorch
- YOLO (Ultralytics)
- NumPy
- Pandas
- Matplotlib
- scikit-learn

## Repository Structure
```text
traffic-sign-detection-recognition/
+-- README.md
+-- requirements.txt
+-- .gitignore
+-- LICENSE
+-- model_card.md
+-- src/
¦   +-- predict.py
¦   +-- train_classifier.py
¦   +-- detect_yolo.py
¦   +-- utils.py
+-- notebooks/
¦   +-- 01_cnn_training.ipynb
¦   +-- 02_yolo_detection.ipynb
¦   +-- 03_yolo_plus_cnn_pipeline.ipynb
+-- samples/
¦   +-- images/
¦   +-- labels/
+-- results/
¦   +-- detection_examples/
¦   +-- confusion_matrix.png
¦   +-- metrics_table.png
¦   +-- pipeline_diagram.png
+-- docs/
    +-- final_report.pdf
    +-- presentation.pdf
```

## Results
- Detection examples: `results/detection_examples/`
- Confusion matrix (sample visualization): `results/confusion_matrix.png`
- Metrics chart (sample visualization): `results/metrics_table.png`
- Pipeline diagram: `results/pipeline_diagram.png`

## Inference (Sample Demo)
Install dependencies:

```bash
pip install -r requirements.txt
```

Run YOLO detection demo (public-safe fallback mode if no private weights are provided):

```bash
python src/detect_yolo.py --images samples/images --out results/detection_examples
```

Run combined pipeline demo:

```bash
python src/predict.py --images samples/images --out results/detection_examples
```

## Limitations
- Public repo does not include full training data or trained checkpoints.
- Demo mode uses fallback/placeholder behavior when private model artifacts are absent.
- Metrics visualizations here are representative for portfolio readability; full experimental logs are private.

## Future Improvements
- Add compact open benchmark subset with reproducible train/val/test split.
- Publish distilled/lightweight model for public inference.
- Add model calibration, uncertainty estimates, and failure-case analysis.
- Add CI checks for notebook/script consistency.

## Data and Model Artifacts
“This repository is a public portfolio version of the project. The full manually annotated dataset, trained weights, and experiment outputs are not publicly released because they represent original annotation and training work. A small sample set and result screenshots are included for demonstration. Full artifacts can be shared upon request for academic review, interview evaluation, or collaboration.”

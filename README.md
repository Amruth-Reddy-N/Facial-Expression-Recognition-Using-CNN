
# Facial Expression Recognition Using Convolutional Neural Networks (CNN)

## Overview
This project implements a Facial Expression Recognition (FER) system capable of detecting human emotions from facial images in real time. Using Convolutional Neural Networks (CNNs) trained on a dataset from Kaggle (FER2013), the model classifies faces into seven emotion categories: happy, sad, surprise, fear, anger, disgust, and neutral. The system integrates with OpenCV for real-time face detection and preprocessing.

---

## Key Features
- Data Preprocessing – Support for FER2013 CSV to image folders; on-the-fly normalization and augmentation.
- CNN Model – Compact VGG-style architecture optimized for 48×48 grayscale inputs.
- Training & Evaluation – Early stopping, learning-rate scheduling, confusion matrix and classification report.
- Real-Time Demo – OpenCV webcam pipeline with Haar-based face detection.
- Reproducible Artifacts – Saved model weights, label map, training history, and evaluation report.

---

## Technical Architecture

### Tech Stack
- Languages: Python
- Libraries: TensorFlow/Keras, OpenCV, NumPy, scikit-learn, Pillow, Matplotlib
- Dataset: FER2013 (Kaggle) – 48×48 grayscale facial images with 7 emotion labels

### Workflow
The following diagram illustrates the complete workflow:

![Workflow Diagram](resources/workflow.png)

Pipeline:
1. Data Preparation – Convert FER2013 CSV into train/val image folders.
2. Data Loading & Augmentation – Directory iterators with normalization and light augmentation.
3. CNN Training – Supervised learning with categorical cross-entropy, Adam, checkpoints.
4. Evaluation – Accuracy, classification report, and confusion matrix on validation set.
5. Inference – Single image inference or real-time webcam demo via OpenCV.

---

## Business Impact
- Customer Experience – Measure sentiment in retail and service environments to improve engagement.
- Healthcare – Non-invasive monitoring of emotional state for well-being applications.
- Education – Gauge student engagement during remote or in-class learning.
- HCI – Enable emotion-aware interfaces that adapt responses to user affect.

---

## How to Use

### 1) Install dependencies
```bash
pip install -r requirements.txt
```

### 2) Prepare the dataset (from Kaggle FER2013)
Download `fer2013.csv` from Kaggle and run:
```bash
python scripts/prepare_from_fer2013_csv.py --csv /path/to/fer2013.csv --val_split 0.15
```

This will populate:
```
data/processed/train/<class>/*.png
data/processed/val/<class>/*.png
```

### 3) Train
```bash
python -m src.train
```

Artifacts will be saved to `artifacts/`:
- `fer_cnn.h5` – model weights
- `labels.json` – id-to-label map
- `history.json` – training/validation curves
- `report.txt` – classification report & confusion matrix

### 4) Inference on a single image
```bash
python -m src.inference --image path/to/face.png
```

### 5) Real-time webcam demo
```bash
python -m src.demo
```

Press `q` to quit the demo window.

---

## Future Enhancements
- Transfer learning with ResNet/EfficientNet backbones.
- ONNX/TensorRT export and edge deployment.
- Improved face detection with RetinaFace or Mediapipe.
- Fairness testing and bias evaluation across demographics.

---

## Notes
- FER is a challenging problem in unconstrained environments; results can vary with lighting, pose, and occlusion.
- For production, consider consent, privacy, and data retention policies.

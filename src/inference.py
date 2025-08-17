
import json
from pathlib import Path
import numpy as np
import cv2
import tensorflow as tf

from src.config import WEIGHTS_PATH, LABELS_PATH
from src.model import build_cnn

def load_model_and_labels():
    labels = json.loads(Path(LABELS_PATH).read_text())
    num_classes = len(labels)
    model = build_cnn(input_shape=(48,48,1), num_classes=num_classes)
    model.load_weights(WEIGHTS_PATH)
    return model, {int(k): v for k,v in labels.items()}

def preprocess_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    img = cv2.resize(img, (48,48))
    img = img.astype("float32")/255.0
    img = np.expand_dims(img, axis=(0,-1))
    return img

def predict_image(image_path):
    model, labels = load_model_and_labels()
    x = preprocess_image(image_path)
    prob = model.predict(x)[0]
    idx = int(np.argmax(prob))
    return {
        "label": labels[idx],
        "probs": {labels[i]: float(p) for i, p in enumerate(prob)}
    }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to face image")
    args = parser.parse_args()
    print(predict_image(args.image))

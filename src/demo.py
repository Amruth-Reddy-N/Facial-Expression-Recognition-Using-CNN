
import json
import time
import numpy as np
import cv2
import tensorflow as tf

from src.config import WEIGHTS_PATH, LABELS_PATH
from src.model import build_cnn

def load_model_and_labels():
    labels = json.loads(open(LABELS_PATH).read())
    num_classes = len(labels)
    model = build_cnn(input_shape=(48,48,1), num_classes=num_classes)
    model.load_weights(WEIGHTS_PATH)
    return model, {int(k): v for k,v in labels.items()}

def main():
    model, labels = load_model_and_labels()
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not open webcam.")
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

            for (x, y, w, h) in faces:
                roi = gray[y:y+h, x:x+w]
                roi = cv2.resize(roi, (48,48)).astype("float32")/255.0
                roi = np.expand_dims(roi, axis=(0,-1))
                prob = model.predict(roi, verbose=0)[0]
                idx = int(np.argmax(prob))
                label = labels[idx]
                conf = prob[idx]

                cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
                cv2.putText(frame, f"{label} ({conf:.2f})", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            cv2.imshow("FER - Press 'q' to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

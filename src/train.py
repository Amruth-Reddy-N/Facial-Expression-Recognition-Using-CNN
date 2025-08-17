
import json
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import tensorflow as tf

from src.config import EPOCHS, WEIGHTS_PATH, HISTORY_PATH, REPORT_PATH
from src.model import build_cnn
from src.data import load_directory_generators

def main():
    train_gen, val_gen, labels = load_directory_generators()
    num_classes = len(labels)

    model = build_cnn(input_shape=(48,48,1), num_classes=num_classes)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(WEIGHTS_PATH), save_best_only=True, monitor="val_accuracy", mode="max"),
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_accuracy", mode="max"),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, verbose=1)
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    # Save training history
    hist = {k: [float(x) for x in v] for k,v in history.history.items()}
    Path(HISTORY_PATH).write_text(json.dumps(hist, indent=2))

    # Evaluate
    val_gen.reset()
    y_prob = model.predict(val_gen)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = val_gen.classes
    target_names = [labels[i] for i in range(len(labels))]

    report = classification_report(y_true, y_pred, target_names=target_names)
    cm = confusion_matrix(y_true, y_pred)
    Path(REPORT_PATH).write_text(report + "\n\nConfusion Matrix:\n" + np.array2string(cm))

    print("Training complete. Best weights saved to:", WEIGHTS_PATH)

if __name__ == "__main__":
    main()

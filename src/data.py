
from pathlib import Path
from typing import Tuple, Dict
import json

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from src.config import TRAIN_DIR, VAL_DIR, IMG_SIZE, BATCH_SIZE, AUGMENT, LABELS_PATH

EMOTIONS = ["angry","disgust","fear","happy","sad","surprise","neutral"]

def load_directory_generators() -> Tuple[tf.keras.preprocessing.image.DirectoryIterator, tf.keras.preprocessing.image.DirectoryIterator, Dict]:
    # Train generator
    if AUGMENT:
        train_datagen = ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest',
            rescale=1./255
        )
    else:
        train_datagen = ImageDataGenerator(rescale=1./255)

    val_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        directory=str(TRAIN_DIR),
        target_size=IMG_SIZE,
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_gen = val_datagen.flow_from_directory(
        directory=str(VAL_DIR),
        target_size=IMG_SIZE,
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Save label map
    labels = {v:k for k,v in train_gen.class_indices.items()}
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    LABELS_PATH.write_text(json.dumps(labels, indent=2))
    return train_gen, val_gen, labels

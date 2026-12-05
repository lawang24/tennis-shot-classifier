"""Pretrained Tennis RNN classifier for 30-frame MoveNet feature windows."""

import json
from pathlib import Path

SPEC = json.loads(Path(__file__).with_name("spec.json").read_text())
JOINTS = SPEC["joints"]
CLASSES = tuple(SPEC["classes"])
WINDOW = SPEC["frames"]
FPS = SPEC["fps"]


def load_classifier(tf, directory):
    # Rebuild only the inspected architecture, then load numeric weights. The
    # old H5 config contains `time_major`, removed from modern Keras GRU.
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(WINDOW, SPEC["channels"])),
        tf.keras.layers.GRU(24, dropout=.1, reset_after=True),
        tf.keras.layers.Dropout(.2),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(len(CLASSES), activation="softmax"),
    ])
    model.load_weights(directory / "tennis_rnn.h5")
    return model


def predict_window(classifier, window):
    """Return named class probabilities for a single prepared feature window."""
    import numpy as np
    inputs = np.asarray(window, dtype=np.float32)
    if inputs.shape != (WINDOW, SPEC["channels"]):
        raise ValueError(f"Expected a {WINDOW} × {SPEC['channels']} feature window")
    probabilities = classifier(inputs[None], training=False).numpy()[0]
    return dict(zip(CLASSES, map(float, probabilities)))

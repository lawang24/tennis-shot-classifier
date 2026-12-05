"""Normalize a window of pose, ball and racket observations for a stroke GRU."""
import numpy as np

from model.stroke_gru import SPEC

OBJECT_FEATURES = SPEC["object_channels"]
SCALE_JOINTS = [5, 6, 11, 12]
HIPS = [11, 12]


def pack_window(rows, joint_count, threshold):
    joint_data = np.zeros((len(rows), joint_count, 3), np.float32)
    for index, row in enumerate(rows):
        if row["joints"] is not None:
            joint_data[index] = row["joints"]
    coordinates = joint_data[:, :, :2]
    confidence = joint_data[:, :, 2]
    visible = confidence >= threshold
    hip_valid = visible[:, HIPS].all(axis=1)
    center = coordinates[:, HIPS].mean(axis=1, keepdims=True)
    torso = np.linalg.norm(coordinates[:, [5, 6]].mean(axis=1) - center[:, 0], axis=1)
    scale_valid = visible[:, SCALE_JOINTS].all(axis=1) & (torso > 1)
    can_normalize = hip_valid & bool(scale_valid.any())
    scale = float(np.median(torso[scale_valid])) if scale_valid.any() else 1.0

    valid = visible & can_normalize[:, None]
    joint_inputs = np.zeros((len(rows), joint_count, 4), np.float32)
    joint_inputs[:, :, :2] = np.where(valid[:, :, None], (coordinates - center) / scale, 0)
    joint_inputs[:, :, 2] = np.where(valid, confidence, 0)
    joint_inputs[:, :, 3] = valid

    object_inputs = np.zeros((len(rows), len(OBJECT_FEATURES)), np.float32)
    for step, row in enumerate(rows):
        if not can_normalize[step]:
            continue
        ball, racket = row["ball"], row["racket"]
        if ball is not None:
            object_inputs[step, :2] = (ball["xy"] - center[step, 0]) / scale
            object_inputs[step, 2] = 1
        if racket is not None:
            object_inputs[step, 3:5] = (racket["xy"] - center[step, 0]) / scale
            object_inputs[step, 5 if racket["status"] == "detected" else 6] = 1
    return joint_inputs.reshape(len(rows), -1), object_inputs, can_normalize

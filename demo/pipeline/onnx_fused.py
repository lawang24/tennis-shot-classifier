"""Native inference with the fused classifier and three ONNX trackers (pose, GridTrackNet ball, racket)."""
import cv2
import numpy as np
import onnxruntime as ort

from demo.features.racket_geometry import ellipse_from_mask, flow_predict
from demo.features.stroke_gru import RASTER, select_near_pose, select_racket
from model.stroke_gru.release import MANIFEST


class Session:
    def __init__(self, path):
        options = ort.SessionOptions()
        # The four sessions run sequentially. Idle session pools should not spin.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, tensor):
        return self.session.run(None, {self.input_name: tensor})


class ReleasedClassifier:
    classes = MANIFEST["classes"]

    def __init__(self, assets):
        self.classify = Session(assets / "classifier.onnx")

    def predict_proba(self, windows):
        # The exported GRU has a fixed batch dimension of one.
        return np.stack([self.classify(window[None])[0][0] for window in windows])


def letterbox(image, size):
    h, w = image.shape[:2]
    gain = size / max(w, h)
    width, height = np.floor(np.array([w, h]) * gain + .5).astype(int)
    dw, dh = (size - width) % 32, (size - height) % 32
    left, top = dw // 2, dh // 2
    padded = cv2.copyMakeBorder(cv2.resize(image, (width, height)), top, dh-top, left, dw-left,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    tensor = cv2.dnn.blobFromImage(padded, 1/255, swapRB=True)
    return tensor, gain, np.array([left, top])


# Width of the pose strip in the 960x540 letterbox resize, 960 pixels of the 1920x1080 raster.
STRIP = 480


def decode_poses(rows, gain, padding):
    poses = []
    for row in rows[rows[:, 4] >= .25][:12]:
        box = np.clip((row[:4].reshape(2, 2) - padding) / gain, 0, RASTER).ravel()
        joints = row[6:].reshape(-1, 3).copy()
        joints[:, :2] = np.clip((joints[:, :2] - padding) / gain, 0, RASTER)
        poses.append({"score": row[4], "box": box, "keypoints": joints})
    return poses


class ReleasedTrackers:
    fused = True
    flow_predict = staticmethod(flow_predict)

    def __init__(self, assets):
        self.pose = Session(assets / "pose.onnx")
        self.pose_strip = Session(assets / "pose-strip.onnx")
        self.grid = Session(assets / "grid.onnx")
        self.racket = Session(assets / "racket.onnx")

    def track_pose(self, frame, previous):
        # pose-strip.onnx is the same pose weights exported for a 544x480 input. With a previous
        # center, pose runs on a 480-pixel-wide strip of the 960x540 resize the full letterbox
        # uses. The first frame, and any frame where the strip finds no near player, use the full frame.
        if previous is not None:
            x0 = int(np.clip(np.floor(previous[0] / 2 + .5) - STRIP // 2, 0, 960 - STRIP))
            half = cv2.resize(frame, (960, 540))
            padded = cv2.copyMakeBorder(half[:, x0:x0 + STRIP], 2, 2, 0, 0, cv2.BORDER_CONSTANT,
                                        value=(114, 114, 114))
            tensor = cv2.dnn.blobFromImage(padded, 1/255, swapRB=True)
            pose, center = select_near_pose(decode_poses(self.pose_strip(tensor)[0][0], .5, np.array([-x0, 2])),
                                            previous)
            if pose is not None:
                return pose, center
        tensor, gain, padding = letterbox(frame, 960)
        return select_near_pose(decode_poses(self.pose(tensor)[0][0], gain, padding), previous)

    def track_ball_group(self, frames):
        """GridTrackNet: five chronological 768x432 BGR frames in, one 1920x1080 position or None each."""
        tensor = np.stack(frames).transpose(0, 3, 1, 2).reshape(1, 15, 432, 768).astype(np.float32) / 255
        output = self.grid(tensor)[0]
        balls = []
        for confidence, dx, dy in output.reshape(5, 3, 27, 48):
            y, x = np.unravel_index(confidence.argmax(), confidence.shape)
            if confidence[y, x] < .5:
                balls.append(None)
                continue
            # Cells are 16 pixels of the 768x432 input; scale with integer floors to the raster.
            px = int(np.floor((int(x) + float(dx[y, x])) * 16))
            py = int(np.floor((int(y) + float(dy[y, x])) * 16))
            balls.append((px * RASTER[0] // 768, py * RASTER[1] // 432))
        return balls

    def racket_detections(self, crop):
        tensor, gain, padding = letterbox(crop, 640)
        boxes, prototypes = self.racket(tensor)
        planes = prototypes[0]
        _, h, w = planes.shape
        height, width = tensor.shape[2:]
        for row in boxes[0]:
            if row[4] < .2 or row[5] != 38:
                continue
            # Crop the mask on its prototype grid before interpolation.
            x0, y0, x1, y1 = np.clip(np.ceil(row[:4] * [w/width, h/height, w/width, h/height]),
                                     0, [w, h, w, h]).astype(int)
            if x1 <= x0 or y1 <= y0:
                continue
            logits = np.zeros((h, w), np.float32)
            logits[y0:y1, x0:x1] = np.einsum("c,cyx->yx", row[6:], planes[:, y0:y1, x0:x1])
            binary = (cv2.resize(logits, (width, height)) > 0).astype(np.uint8)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                yield [np.clip((p.reshape(-1, 2) - padding) / gain, 0, crop.shape[:2][::-1])
                       for p in contours], row[4]

    def track_racket(self, frame, pose):
        return select_racket(pose, frame, self.racket_detections, ellipse_from_mask)

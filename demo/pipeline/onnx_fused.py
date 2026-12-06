"""Native inference with the fused classifier and three ONNX trackers from the browser release."""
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


class ReleasedTrackers:
    fused = True
    flow_predict = staticmethod(flow_predict)

    def __init__(self, assets):
        self.pose = Session(assets / "pose.onnx")
        self.ball = Session(assets / "ball.onnx")
        self.racket = Session(assets / "racket.onnx")

    def track_pose(self, frame, previous):
        tensor, gain, padding = letterbox(frame, 960)
        rows = self.pose(tensor)[0][0]
        poses = []
        for row in rows[rows[:, 4] >= .25][:12]:
            box = np.clip((row[:4].reshape(2, 2) - padding) / gain, 0, RASTER).ravel()
            joints = row[6:].reshape(-1, 3).copy()
            joints[:, :2] = np.clip((joints[:, :2] - padding) / gain, 0, RASTER)
            poses.append({"score": row[4], "box": box, "keypoints": joints})
        return select_near_pose(poses, previous)

    def track_ball(self, frame, previous, oldest, last_xy):
        # TrackNet consumes newest-first BGR planes, unlike the two RGB YOLO models.
        images = [cv2.resize(image, (640, 360)) for image in (frame, previous, oldest)]
        tensor = np.concatenate(images, axis=2).transpose(2, 0, 1)[None].astype(np.float32) / 255
        mask = self.ball(tensor)[0][0]
        circles = cv2.HoughCircles(mask, cv2.HOUGH_GRADIENT, 1, 1, param1=50, param2=2, minRadius=2, maxRadius=7)
        if circles is not None:
            for x, y, _ in circles[0]:
                position = (3 * x, 3 * y)
                if last_xy[0] is None or np.linalg.norm(np.subtract(position, last_xy)) < 180:
                    return position
        return None, None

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

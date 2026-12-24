"""OpenCV CPU inference for the official DWPose 133-point ONNX release.

Inference conventions follow IDEA-Research/DWPose opencv_onnx, Apache-2.0.
https://github.com/IDEA-Research/DWPose/tree/opencv_onnx/ControlNet-v1-1-nightly/annotator/dwpose
"""

from pathlib import Path

import cv2
import numpy as np


DETECTOR_NAME = "yolox_l.onnx"
POSE_NAME = "dw-ll_ucoco_384.onnx"
DETECTOR_SIZE = 640
POSE_WIDTH_HEIGHT = (288, 384)
POINT_COUNT = 133
PERSON_SCORE_MIN = .3
SIMCC_RATIO = 2
BGR_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float64)
BGR_STD = np.array([58.395, 57.12, 57.375], dtype=np.float64)


def _detector_input(bgr):
    image_height, image_width = bgr.shape[:2]
    ratio = min(DETECTOR_SIZE / image_height, DETECTOR_SIZE / image_width)
    width, height = int(image_width * ratio), int(image_height * ratio)
    padded = np.full((DETECTOR_SIZE, DETECTOR_SIZE, 3), 114, dtype=np.uint8)
    padded[:height, :width] = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32), ratio


def _make_detector_grid():
    cells, strides = [], []
    for stride in (8, 16, 32):
        side = DETECTOR_SIZE // stride
        xx, yy = np.meshgrid(np.arange(side), np.arange(side))
        cells.append(np.stack((xx, yy), axis=-1).reshape(-1, 2))
        strides.append(np.full((side * side, 1), stride))
    return np.concatenate(cells), np.concatenate(strides)


DETECTOR_GRID, DETECTOR_STRIDES = _make_detector_grid()


def _best_person_box(predictions, ratio):
    expected = (1, len(DETECTOR_GRID), 85)
    if predictions.shape != expected:
        raise ValueError(f"Expected raw YOLOX output {expected}, got {predictions.shape}")
    values = predictions[0]
    person_scores = values[:, 4] * values[:, 5]
    candidates = np.flatnonzero(np.isfinite(person_scores) & (person_scores > PERSON_SCORE_MIN))
    if not len(candidates):
        return None
    # Person is COCO class 0. The first per-class NMS pick is the top-score box.
    best = candidates[person_scores[candidates].argmax()]
    stride = DETECTOR_STRIDES[best]
    center = (values[best, :2].astype(float) + DETECTOR_GRID[best]) * stride
    extent = np.exp(values[best, 2:4].astype(float)) * stride / 2.
    bounds = np.concatenate((center - extent, center + extent)) / ratio
    if not np.isfinite(bounds).all() or np.any(bounds[2:] <= bounds[:2]):
        return None
    return bounds


def _pose_input(bgr, box):
    center = .5 * (box[:2] + box[2:])
    scale = 1.25 * (box[2:] - box[:2])
    width, height = POSE_WIDTH_HEIGHT
    aspect = width / height
    scale = np.array([max(scale[0], scale[1] * aspect), max(scale[1], scale[0] / aspect)])
    # The published angle-zero affine maps this padded box to the full pose input frame.
    half_x = np.array([.5 * scale[0], 0.])
    half_y = np.array([0., .5 * scale[0]])
    source = np.asarray([center, center - half_y, center - half_y - half_x], dtype=np.float32)
    target = np.array([[width / 2., height / 2.],
                       [width / 2., (height - width) / 2.],
                       [0., (height - width) / 2.]], dtype=np.float32)
    mapping = cv2.getAffineTransform(source, target)
    crop = cv2.warpAffine(bgr, mapping, POSE_WIDTH_HEIGHT, flags=cv2.INTER_LINEAR)
    normalized = (crop - BGR_MEAN) / BGR_STD
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None], dtype=np.float32), center, scale


def _pose_decode(outputs, center, scale):
    if len(outputs) != 2:
        raise ValueError(f"Expected two DWPose SimCC outputs, got {len(outputs)}")
    by_shape = {array.shape: array for array in outputs}
    width, height = POSE_WIDTH_HEIGHT
    x_shape, y_shape = (1, POINT_COUNT, width * SIMCC_RATIO), (1, POINT_COUNT, height * SIMCC_RATIO)
    if x_shape not in by_shape or y_shape not in by_shape:
        raise ValueError(f"Unexpected DWPose SimCC shapes {list(by_shape)}")
    horizontal, vertical = by_shape[x_shape][0], by_shape[y_shape][0]
    scores = np.minimum(horizontal.max(axis=-1), vertical.max(axis=-1))
    peaks = np.column_stack((horizontal.argmax(axis=-1), vertical.argmax(axis=-1))).astype(np.float32)
    peaks[scores <= 0] = -1.
    points = peaks / SIMCC_RATIO / POSE_WIDTH_HEIGHT * scale + center - scale / 2.
    return points, scores


def _read_cpu_net(path):
    # Windows OpenCV may pass filenames through an ANSI-only file API.
    source = path.resolve(strict=True)
    data = str(source) if str(source).isascii() else np.fromfile(source, dtype=np.uint8)
    net = cv2.dnn.readNetFromONNX(data)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


class DWPose:
    """Read the highest-scoring person in a native uint8 OpenCV BGR frame."""

    def __init__(self, weights_folder=None, *, detector_path=None, pose_path=None):
        if detector_path is None or pose_path is None:
            if weights_folder is None:
                raise ValueError("DWPose requires either an asset folder or explicit ONNX paths")
            weights_folder = Path(weights_folder)
            detector_path = weights_folder / DETECTOR_NAME
            pose_path = weights_folder / POSE_NAME
        self.detector = _read_cpu_net(Path(detector_path))
        self.pose = _read_cpu_net(Path(pose_path))
        self.detector_outputs = self.detector.getUnconnectedOutLayersNames()
        self.pose_outputs = self.pose.getUnconnectedOutLayersNames()

    def infer(self, bgr):
        """Return native 133×2 coordinates, SimCC scores, and xyxy box or None."""
        if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8 or min(bgr.shape[:2]) < 2:
            raise ValueError("Expected a native uint8 three-channel BGR image")
        det_input, ratio = _detector_input(bgr)
        self.detector.setInput(det_input)
        predictions, = self.detector.forward(self.detector_outputs)
        box = _best_person_box(predictions, ratio)
        if box is None:
            return None
        pose_input, center, scale = _pose_input(bgr, box)
        self.pose.setInput(pose_input)
        outputs = self.pose.forward(self.pose_outputs)
        points, scores = _pose_decode(outputs, center, scale)
        return points, scores, box

"""SCRFD 人脸检测器（ONNX Runtime 推理，输出 bbox + 5 关键点）。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

STRIDES = (8, 16, 32)
NUM_ANCHORS = 2


@dataclass
class FaceDetection:
    bbox: np.ndarray  # [x1, y1, x2, y2]
    kps: np.ndarray  # (5, 2)
    score: float

    @property
    def width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return float(self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        return max(self.width, 0.0) * max(self.height, 0.0)


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for i in range(0, distance.shape[1], 2):
        preds.append(points[:, 0] + distance[:, i])
        preds.append(points[:, 1] + distance[:, i + 1])
    return np.stack(preds, axis=-1)


def _nms(dets: np.ndarray, thresh: float) -> list[int]:
    if dets.shape[0] == 0:
        return []
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= thresh]
    return keep


class SCRFDDetector:
    """SCRFD (det_10g.onnx) 前向 + 解码。"""

    def __init__(
        self,
        session,
        input_size=(640, 640),
        score_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        num_anchors: int = NUM_ANCHORS,
    ):
        self.session = session
        self.input_w, self.input_h = int(input_size[0]), int(input_size[1])
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.num_anchors = int(num_anchors)
        self.input_name = session.get_inputs()[0].name
        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._groups = self._plan_outputs()

    def _plan_outputs(self) -> list[dict]:
        """根据输出张量形状自动识别每个 stride 对应的 score/bbox/kps 输出。"""
        groups: dict[int, dict] = {}
        for idx, out in enumerate(self.session.get_outputs()):
            shape = [d for d in out.shape if d is not None]
            if len(shape) == 3 and shape[0] == 1:
                _, num, last = shape
            elif len(shape) == 2:
                num, last = shape
            else:
                raise RuntimeError(f"无法识别检测模型输出形状：{out.name} {out.shape}")
            if not (isinstance(num, int) and isinstance(last, int)):
                raise RuntimeError(f"无法识别检测模型输出形状：{out.name} {out.shape}")
            if last == 1:
                kind = "score"
            elif last == 4:
                kind = "bbox"
            elif last == 10:
                kind = "kps"
            else:
                raise RuntimeError(f"未知的检测输出维度：{out.name} {shape}")
            grp = groups.setdefault(num, {"stride": 0, "feat": 0})
            grp[kind] = idx
            grid = num // self.num_anchors
            side = int(round(math.sqrt(grid)))
            grp["feat"] = side
            grp["stride"] = int(round(self.input_w / side)) if side > 0 else 0
        result = []
        for num, grp in groups.items():
            if not {"score", "bbox", "kps"} <= set(grp):
                raise RuntimeError(f"检测模型输出不完整：{grp}")
            if grp["stride"] <= 0:
                raise RuntimeError(f"无法推断检测输出 stride：num={num}")
            result.append(grp)
        result.sort(key=lambda g: g["stride"])
        return result

    def _anchors(self, feat_h: int, feat_w: int, stride: int) -> np.ndarray:
        key = (feat_h, feat_w, stride)
        if key not in self._anchor_cache:
            centers = np.stack(np.mgrid[:feat_h, :feat_w][::-1], axis=-1).astype(np.float32)
            centers = (centers * stride).reshape((-1, 2))
            if self.num_anchors > 1:
                centers = np.stack([centers] * self.num_anchors, axis=1).reshape((-1, 2))
            self._anchor_cache[key] = centers
        return self._anchor_cache[key]

    def detect(self, img: np.ndarray, score_threshold: float | None = None) -> list[FaceDetection]:
        """对 BGR 图像做人脸检测，按置信度从高到低返回。"""
        thresh = self.score_threshold if score_threshold is None else float(score_threshold)
        img_h, img_w = img.shape[:2]
        im_ratio = float(img_h) / float(img_w)
        model_ratio = float(self.input_h) / float(self.input_w)
        if im_ratio > model_ratio:
            new_h = self.input_h
            new_w = int(round(new_h / im_ratio))
        else:
            new_w = self.input_w
            new_h = int(round(new_w * im_ratio))
        new_w = max(1, min(new_w, self.input_w))
        new_h = max(1, min(new_h, self.input_h))
        det_scale = float(new_h) / float(img_h)

        canvas = np.zeros((self.input_h, self.input_w, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = cv2.resize(img, (new_w, new_h))
        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 128.0, (self.input_w, self.input_h), (127.5, 127.5, 127.5), swapRB=True
        )
        outs = self.session.run(None, {self.input_name: blob})

        all_dets = []
        for grp in self._groups:
            stride = grp["stride"]
            feat = grp["feat"]
            scores = np.asarray(outs[grp["score"]]).reshape(-1)
            inds = np.where(scores >= thresh)[0]
            if inds.size == 0:
                continue
            bbox_preds = np.asarray(outs[grp["bbox"]]).reshape(-1, 4)[inds] * stride
            kps_preds = np.asarray(outs[grp["kps"]]).reshape(-1, 10)[inds] * stride
            anchors = self._anchors(feat, feat, stride)[inds]
            bboxes = _distance2bbox(anchors, bbox_preds) / det_scale
            kpss = _distance2kps(anchors, kps_preds) / det_scale
            dets = np.concatenate(
                [bboxes, scores[inds].reshape(-1, 1), kpss], axis=1
            ).astype(np.float32)
            all_dets.append(dets)

        if not all_dets:
            return []
        dets = np.concatenate(all_dets, axis=0)
        keep = _nms(dets, self.nms_threshold)
        results = []
        for i in keep:
            row = dets[i]
            results.append(
                FaceDetection(
                    bbox=row[:4].astype(np.float32),
                    kps=row[5:15].reshape(5, 2).astype(np.float32),
                    score=float(row[4]),
                )
            )
        results.sort(key=lambda d: d.score, reverse=True)
        return results

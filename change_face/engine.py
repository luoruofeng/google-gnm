"""换脸引擎：组合检测、身份特征、换脸模型，并提供带时序平滑的换脸会话。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import ConfigNode
from .models import FaceRecognizer, FaceSwapper
from .runtime import create_session, prepare_dll_dirs
from .scrfd import SCRFDDetector


def read_image(path: str | Path) -> np.ndarray:
    """读取图片（支持中文路径），返回 BGR 数组。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"图片不存在：{p}")
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法解码图片：{p}")
    return img


class LandmarkSmoother:
    """在连续帧之间对同一张脸的关键点做指数平滑，抑制换脸抖动。"""

    def __init__(self, alpha: float = 0.0):
        self.alpha = float(alpha)
        self._prev: list[np.ndarray] = []

    def reset(self) -> None:
        self._prev.clear()

    def smooth(self, kpss: list[np.ndarray]) -> list[np.ndarray]:
        if not kpss:
            self._prev = []
            return []
        if self.alpha <= 0.0 or not self._prev:
            self._prev = [k.astype(np.float32).copy() for k in kpss]
            return [k.astype(np.float32) for k in kpss]

        out: list[np.ndarray] = []
        new_prev: list[np.ndarray] = []
        used: set[int] = set()
        for kps in kpss:
            kps = kps.astype(np.float32)
            center = kps.mean(axis=0)
            size = float(np.linalg.norm(kps[1] - kps[0]))  # 两眼间距近似尺度
            best_idx, best_dist = -1, 1e18
            for i, prev in enumerate(self._prev):
                if i in used:
                    continue
                dist = float(np.linalg.norm(prev.mean(axis=0) - center))
                if dist < best_dist:
                    best_idx, best_dist = i, dist
            if best_idx >= 0 and best_dist < max(size * 0.8, 8.0):
                smoothed = self.alpha * self._prev[best_idx] + (1.0 - self.alpha) * kps
                used.add(best_idx)
            else:
                smoothed = kps
            out.append(smoothed.astype(np.float32))
            new_prev.append(smoothed.copy())
        self._prev = new_prev
        return out


class FaceSwapEngine:
    """加载全部模型，提供从源图计算身份、按帧换脸的能力。"""

    def __init__(self, config: ConfigNode):
        self.config = config
        self.dll_dirs = prepare_dll_dirs(config)

        det_cfg = config.detector
        det_session = create_session(config, config.paths.detector_model, label="detector")
        self.detector = SCRFDDetector(
            det_session,
            input_size=det_cfg.get("input_size", [640, 640]),
            score_threshold=det_cfg.get("score_threshold", 0.5),
            nms_threshold=det_cfg.get("nms_threshold", 0.4),
        )

        rec_session = create_session(config, config.paths.recognizer_model, label="recognizer")
        self.recognizer = FaceRecognizer(rec_session)

        swap_session = create_session(config, config.paths.swapper_model, label="swapper")
        self.swapper = FaceSwapper(
            swap_session,
            config.paths.swapper_model,
            input_mean=float(config.swap.get("swapper_input_mean", 0.0)),
            input_std=float(config.swap.get("swapper_input_std", 255.0)),
        )

        self.providers = {
            "detector": det_session.get_providers(),
            "recognizer": rec_session.get_providers(),
            "swapper": swap_session.get_providers(),
        }
        self._latent_cache: dict[str, np.ndarray] = {}

    @property
    def cuda_active(self) -> bool:
        return any("CUDAExecutionProvider" in p for p in self.providers.values())

    def _select_source_face(self, image_bgr: np.ndarray):
        swap_cfg = self.config.swap
        dets = self.detector.detect(image_bgr, score_threshold=swap_cfg.get("source_min_score", 0.5))
        dets = [d for d in dets if d.area > 0]
        if not dets:
            raise ValueError("源图中没有检测到人脸，请更换更清晰的正面人脸图片")
        dets.sort(key=lambda d: d.area, reverse=True)
        index = int(swap_cfg.get("source_face_index", 0) or 0)
        index = max(0, min(index, len(dets) - 1))
        return dets[index]

    def latent_from_image(self, image_bgr: np.ndarray) -> np.ndarray:
        """从源图中提取身份 latent 向量。"""
        face = self._select_source_face(image_bgr)
        embedding = self.recognizer.embed(image_bgr, face.kps)
        return self.swapper.latent_from_embedding(embedding)

    def latent_from_file(self, path: str | Path) -> np.ndarray:
        return self.latent_from_image(read_image(path))

    def cached_latent(self, key: str, path: str | Path) -> np.ndarray:
        if key not in self._latent_cache:
            self._latent_cache[key] = self.latent_from_file(path)
        return self._latent_cache[key]

    def create_swap_session(self, latent: np.ndarray) -> "SwapSession":
        return SwapSession(self, latent)

    def _detect_targets(self, frame_bgr: np.ndarray, smoother: LandmarkSmoother | None):
        """检测目标人脸并做时序平滑，返回关键点列表（无目标返回 None）。"""
        swap_cfg = self.config.swap
        dets = self.detector.detect(frame_bgr)
        min_size = float(swap_cfg.get("min_face_size", 32) or 0)
        dets = [d for d in dets if d.width >= min_size and d.height >= min_size]
        if not dets:
            if smoother is not None:
                smoother.reset()
            return None
        dets.sort(key=lambda d: d.area, reverse=True)
        if str(swap_cfg.get("target_face_select", "largest")).lower() != "all":
            dets = dets[:1]
        kpss = [d.kps for d in dets]
        if smoother is not None and swap_cfg.get("smooth_landmarks", True):
            kpss = smoother.smooth(kpss)
        return kpss

    def swap_frame(self, frame_bgr: np.ndarray, latent: np.ndarray, smoother: LandmarkSmoother | None = None) -> np.ndarray:
        kpss = self._detect_targets(frame_bgr, smoother)
        if kpss is None:
            return frame_bgr
        swap_cfg = self.config.swap
        out = frame_bgr
        for kps in kpss:
            out = self.swapper.apply(
                out,
                kps,
                latent,
                mask_scale=float(swap_cfg.get("mask_scale", 1.1)),
                mask_blur=float(swap_cfg.get("mask_blur", 0.0)),
                color_match=str(swap_cfg.get("color_match", "mean_std")),
                output_range=str(swap_cfg.get("output_range", "auto")),
                sharpen=float(swap_cfg.get("sharpen", 0.35)),
            )
        return out


class SwapSession:
    """一次换脸任务/视频流的状态（固定的源身份 + 独立的关键点平滑器）。"""

    def __init__(self, engine: FaceSwapEngine, latent: np.ndarray):
        self.engine = engine
        self.latent = latent
        alpha = float(engine.config.swap.get("smooth_alpha", 0.45) or 0.0)
        self.smoother = LandmarkSmoother(alpha)

    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        return self.engine.swap_frame(frame_bgr, self.latent, self.smoother)

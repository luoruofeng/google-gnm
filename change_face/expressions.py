"""面部表情提取：基于 MediaPipe Face Landmarker 的 52 个 ARKit blendshape。

支持视频文件逐帧提取与摄像头实时逐帧提取；输出顺序稳定的表情轨道，
可直接交给 Blender 端脚本写入形态键/面部骨骼关键帧。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from .config import ConfigNode

# MediaPipe Face Landmarker 输出的 52 个 blendshape 名称（顺序固定）
ARKIT_BLENDSHAPES: tuple[str, ...] = (
    "_neutral",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
)


@dataclass
class ExpressionTrack:
    """一条表情轨道：fps + 逐帧 blendshape 分数（顺序同 names）。"""

    fps: float
    names: list[str] = field(default_factory=lambda: list(ARKIT_BLENDSHAPES))
    frames: list[list[float]] = field(default_factory=list)
    detected: list[bool] = field(default_factory=list)
    source: str = ""

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    @property
    def num_detected(self) -> int:
        return sum(1 for d in self.detected if d)

    def append(self, values: dict[str, float], detected: bool) -> None:
        self.frames.append([float(values.get(n, 0.0)) for n in self.names])
        self.detected.append(bool(detected))

    def to_dict(self) -> dict:
        return {
            "fps": float(self.fps),
            "names": list(self.names),
            "frames": self.frames,
            "detected": self.detected,
            "source": self.source,
        }

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)
        return p


class ExpressionExtractor:
    """逐帧提取 52 个 blendshape，带指数平滑、增益与丢脸衰减。"""

    def __init__(self, cfg: ConfigNode):
        ecfg = cfg.get("expression") or {}
        self.cfg = cfg
        self.ecfg = ecfg
        model_path = Path(cfg.paths.face_landmarker_model)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"缺少 MediaPipe Face Landmarker 模型：{model_path}（运行 change_face download-models 下载）"
            )
        # 抑制 MediaPipe 的冗余日志
        os.environ.setdefault("GLOG_minloglevel", "3")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._vision = vision
        self._mp_python = mp_python
        num_faces = max(1, int(ecfg.get("max_faces", 1) or 1))
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=num_faces,
            min_face_detection_confidence=float(ecfg.get("min_detection_confidence", 0.5)),
            min_face_presence_confidence=float(ecfg.get("min_presence_confidence", 0.5)),
            min_tracking_confidence=float(ecfg.get("min_tracking_confidence", 0.5)),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

        self.names: list[str] = list(ARKIT_BLENDSHAPES)
        self.smooth_alpha = float(ecfg.get("smooth_alpha", 0.5) or 0.0)
        self.gain = float(ecfg.get("gain", 1.0) if ecfg.get("gain", 1.0) is not None else 1.0)
        self.lost_decay = float(ecfg.get("lost_decay", 0.85) if ecfg.get("lost_decay", 0.85) is not None else 0.85)
        self.lost_decay = max(0.0, min(1.0, self.lost_decay))

        self._prev: dict[str, float] | None = None
        self._last_ts = -1
        self._lost = 0

    def reset(self) -> None:
        self._prev = None
        self._last_ts = -1
        self._lost = 0

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass

    def process(self, frame_bgr, timestamp_ms: float) -> tuple[dict[str, float], bool]:
        """处理一帧 BGR 图像，返回 (blendshape 字典, 是否检测到人脸)。"""
        import numpy as np

        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return self._on_lost(), False
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = int(round(float(timestamp_ms)))
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        result = self._landmarker.detect_for_video(mp_image, ts)
        blendshapes = getattr(result, "face_blendshapes", None) or []
        if not blendshapes:
            return self._on_lost(), False
        # 只取第一张脸（num_faces 默认 1）
        raw = {str(c.category_name): float(c.score) for c in blendshapes[0]}
        if raw:
            # 以模型实际输出的名称为准，保持稳定顺序
            self.names = list(raw.keys())
        self._lost = 0
        values = self._smooth_values(raw)
        return values, True

    def _smooth_values(self, raw: dict[str, float]) -> dict[str, float]:
        alpha = max(0.0, min(0.95, self.smooth_alpha))
        prev = self._prev or {}
        values: dict[str, float] = {}
        for name in self.names:
            cur = raw.get(name, 0.0) * self.gain
            cur = max(0.0, min(1.0, cur))
            if alpha > 0 and name in prev:
                cur = alpha * prev[name] + (1.0 - alpha) * cur
            values[name] = cur
        if self._prev is None:
            self._prev = {}
        # 保留模型新增的名称，避免丢失
        for name, score in raw.items():
            if name not in values:
                cur = max(0.0, min(1.0, score * self.gain))
                values[name] = cur
        self._prev = values
        return values

    def _on_lost(self) -> dict[str, float]:
        self._lost += 1
        prev = self._prev
        if prev is None:
            return {n: 0.0 for n in self.names}
        hold = int(self.ecfg.get("lost_hold_frames", 2) or 0)
        factor = 1.0 if self._lost <= hold else self.lost_decay
        values = {n: prev.get(n, 0.0) * factor for n in self.names}
        self._prev = values
        return values


def _reader_for(cfg: ConfigNode, input_path, width, height, start_s, duration, start_frame):
    from .video import Cv2Reader, FFmpegReader, resolve_executable

    use_ffmpeg = bool(cfg.video.get("use_ffmpeg", True)) and resolve_executable(cfg, "ffmpeg")
    if use_ffmpeg:
        return FFmpegReader(resolve_executable(cfg, "ffmpeg"), input_path, width, height, start_s, duration)
    return Cv2Reader(input_path, start_frame)


def extract_expressions_from_video(
    cfg: ConfigNode,
    input_path: str | Path,
    start: float | None = None,
    end: float | None = None,
    progress_cb=None,
    cancel_event=None,
) -> ExpressionTrack:
    """从视频文件（可截取 [start, end) 片段）提取完整表情轨道。"""
    from .video import ProgressInfo, probe_video

    t_all = time.time()
    meta = probe_video(cfg, input_path)
    fps = meta["fps"] or 30.0
    width, height = meta["width"], meta["height"]
    total_duration = meta["duration"]
    start_s = max(0.0, float(start or 0.0))
    if end is not None and float(end) > 0:
        end_s = min(float(end), total_duration) if total_duration > 0 else float(end)
    else:
        end_s = total_duration if total_duration > 0 else 0.0
    if end_s > 0 and end_s <= start_s:
        raise ValueError(
            f"结束时间必须大于开始时间：start={start_s}s, end={end_s}s（视频总时长约 {total_duration:.2f}s）"
        )
    duration = (end_s - start_s) if end_s > 0 else None
    start_frame = int(round(start_s * fps))
    total = max(1, int(round(duration * fps))) if duration else max(meta["frames"], 1)

    extractor = ExpressionExtractor(cfg)
    track = ExpressionTrack(fps=fps, names=list(extractor.names), source=str(input_path))
    reader = _reader_for(cfg, input_path, width, height, start_s, duration, start_frame)
    every = max(1, int(cfg.video.get("progress_every", 5) or 1))
    last_cb = time.time()
    done = 0
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                break
            frame = reader.read()
            if frame is None:
                break
            ts_ms = done * 1000.0 / fps
            values, detected = extractor.process(frame, ts_ms)
            if extractor.names != track.names:
                # 首次检测后模型给出的名称顺序，保持轨道列对齐
                track.names = list(extractor.names)
            track.append(values, detected)
            done += 1
            now = time.time()
            if progress_cb is not None and (done % every == 0 or now - last_cb > 0.25):
                last_cb = now
                elapsed = now - t_all
                progress_cb(
                    ProgressInfo(
                        frame=done,
                        total=max(total, done),
                        fps=done / max(elapsed, 1e-6),
                        elapsed=elapsed,
                        percent=min(100.0, 100.0 * done / max(total, done)),
                    )
                )
    finally:
        reader.release()
        extractor.close()

    elapsed = time.time() - t_all
    if progress_cb is not None:
        progress_cb(
            ProgressInfo(
                frame=done,
                total=max(total, done),
                fps=done / max(elapsed, 1e-6),
                elapsed=elapsed,
                percent=100.0,
            )
        )
    return track


class WebcamExpressionCollector:
    """摄像头实时表情采集：每帧写入轨道，退出时冻结为可保存的轨道。"""

    def __init__(self, cfg: ConfigNode):
        self.extractor = ExpressionExtractor(cfg)
        self.track = ExpressionTrack(fps=float(cfg.camera.get("fps", 30)), names=list(self.extractor.names), source="webcam")
        self._t0: float | None = None

    def feed(self, frame_bgr, timestamp_ms: float | None = None) -> tuple[dict[str, float], bool]:
        if timestamp_ms is None:
            if self._t0 is None:
                self._t0 = time.perf_counter()
            timestamp_ms = (time.perf_counter() - self._t0) * 1000.0
        values, detected = self.extractor.process(frame_bgr, timestamp_ms)
        if self.extractor.names != self.track.names:
            self.track.names = list(self.extractor.names)
        self.track.append(values, detected)
        return values, detected

    def finish(self, measured_fps: float | None = None) -> ExpressionTrack:
        try:
            self.extractor.close()
        except Exception:
            pass
        n = self.track.num_frames
        cfg_fps = float(self.track.fps or 30.0)
        if measured_fps and measured_fps > 1.0:
            # 以实际采集帧率估算轨道时长，避免动画节奏失真
            self.track.fps = float(measured_fps)
        elif n > 1 and self._t0 is not None:
            pass
        else:
            self.track.fps = cfg_fps
        return self.track

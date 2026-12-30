"""摄像头实时采集：GNM 全身动作 + 表情，退出时生成轨道并写入 .blend。"""

from __future__ import annotations

import sys
import time

import cv2

from .body import BodyPoseExtractor
from .config import ConfigNode
from .model import BodyModel
from .track import BodyMotionTrack


def open_camera(cfg: ConfigNode) -> cv2.VideoCapture:
    """按配置打开摄像头（Windows 下依次尝试 dshow / msmf / 默认后端）。"""
    ccfg = cfg.get("camera") or {}
    index = int(ccfg.get("index", 0) or 0)
    width = int(ccfg.get("width", 1280) or 0)
    height = int(ccfg.get("height", 720) or 0)
    fps = float(ccfg.get("fps", 30) or 0)
    backend_name = str(ccfg.get("backend", "auto") or "auto").lower()

    backends: list[int | None]
    if sys.platform.startswith("win"):
        mapping = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}
        if backend_name in mapping:
            backends = [mapping[backend_name]]
        else:
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, None]
    else:
        mapping = {"v4l2": getattr(cv2, "CAP_V4L2", None)}
        if backend_name in mapping and mapping[backend_name] is not None:
            backends = [mapping[backend_name]]
        else:
            backends = [None]

    last_err = None
    for backend in backends:
        try:
            cap = cv2.VideoCapture(index, backend) if backend is not None else cv2.VideoCapture(index)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            continue
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            continue
        if width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps > 0:
            cap.set(cv2.CAP_PROP_FPS, fps)
        ok, _ = cap.read()
        if ok:
            return cap
        cap.release()
    raise RuntimeError(
        f"无法打开摄像头 {index}（{last_err or '未检测到设备或权限被占用'}）；"
        "请检查 camera.index，或先用 video 子命令处理视频文件"
    )


class WebcamCollector:
    """逐帧采集摄像头画面并累积动作/表情轨道。"""

    def __init__(self, cfg: ConfigNode, model: BodyModel, gain: float | None = None):
        self.cfg = cfg
        self.model = model
        self.extractor = BodyPoseExtractor(cfg, model, gain=gain)
        self.track = BodyMotionTrack(
            fps=30.0,
            joint_names=list(model.joint_names),
            joint_parents=list(model.parents),
            expression_names=list(model.expression_names),
            source="webcam",
        )
        self.timestamps: list[float] = []

    def process(self, frame_bgr, timestamp_ms: float) -> dict:
        result = self.extractor.process(frame_bgr, timestamp_ms)
        self.track.append(result)
        self.timestamps.append(float(timestamp_ms))
        return result

    def finish(self) -> BodyMotionTrack:
        if len(self.timestamps) >= 2:
            dt = (self.timestamps[-1] - self.timestamps[0]) / 1000.0
            if dt > 0:
                self.track.fps = (len(self.timestamps) - 1) / dt
        if self.track.fps <= 0:
            self.track.fps = 30.0
        self.extractor.close()
        return self.track


def run_webcam(
    cfg: ConfigNode,
    collector: WebcamCollector,
    show: bool | None = None,
    stop_event=None,
) -> dict:
    """打开摄像头实时采集，可选弹窗预览（按 q/ESC 退出），返回统计信息。"""
    ccfg = cfg.get("camera") or {}
    cap = open_camera(cfg)
    if show is None:
        show = bool(ccfg.get("show", True))
    mirror = bool(ccfg.get("mirror", True))
    window_name = str(ccfg.get("window_title", "change_blender_body"))
    warmup = int(ccfg.get("warmup_frames", 5) or 0)

    for _ in range(max(0, warmup)):
        cap.read()

    t0 = time.perf_counter()
    frames = 0
    hud_fps = 0.0
    last_hud_t = t0
    last_hud_frames = 0
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            ts_ms = (time.perf_counter() - t0) * 1000.0
            result = collector.process(frame, ts_ms)
            frames += 1

            now = time.perf_counter()
            if now - last_hud_t >= 0.5:
                hud_fps = (frames - last_hud_frames) / max(1e-6, now - last_hud_t)
                last_hud_t = now
                last_hud_frames = frames

            if show:
                display = frame.copy()
                body_ok = "OK" if result.get("body_detected") else "--"
                face_ok = "OK" if result.get("face_detected") else "--"
                cv2.putText(
                    display,
                    f"FPS {hud_fps:5.1f}  Body {body_ok}  Face {face_ok}  frames {frames}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0) if result.get("body_detected") else (0, 200, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(window_name, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
    finally:
        cap.release()
        if show:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
    elapsed = time.perf_counter() - t0
    return {
        "frames": frames,
        "elapsed": elapsed,
        "fps": frames / elapsed if elapsed > 0 else 0.0,
    }

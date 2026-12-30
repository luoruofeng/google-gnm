"""实时摄像头换脸：采集、逐帧换脸、窗口预览/录制/推流。"""

from __future__ import annotations

import threading
import time

import cv2

from .config import ConfigNode
from .engine import SwapSession
from .video import open_writer

_BACKENDS = {
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "any": cv2.CAP_ANY,
}


def open_camera(cfg: ConfigNode) -> cv2.VideoCapture:
    cam = cfg.camera
    index = int(cam.get("index", 0))
    backend = _BACKENDS.get(str(cam.get("backend", "any")).lower(), cv2.CAP_ANY)
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened() and backend != cv2.CAP_ANY:
        cap = cv2.VideoCapture(index, cv2.CAP_ANY)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头 index={index}（后台程序占用或设备不存在？）")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam.get("width", 1280)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam.get("height", 720)))
    cap.set(cv2.CAP_PROP_FPS, int(cam.get("fps", 30)))
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


def run_webcam(
    session: SwapSession | None,
    cfg: ConfigNode,
    output: str | None = None,
    show: bool | None = None,
    stop_event: threading.Event | None = None,
    on_frame=None,
    raw_frame_cb=None,
) -> dict:
    """实时摄像头主循环。session=None 时只采集/预览不换脸。show=True 时弹出预览窗口（需在主线程调用）。"""
    cam = cfg.camera
    show = bool(cam.get("show", True)) if show is None else bool(show)
    mirror = bool(cam.get("mirror", True))
    warmup = int(cam.get("warmup_frames", 5) or 0)
    jpeg_quality = int(cam.get("jpeg_quality", 85))

    cap = open_camera(cfg)
    writer = None
    title = str(cam.get("window_title", "change_face"))
    stats = {"fps": 0.0, "latency_ms": 0.0, "frames": 0}
    try:
        first = None
        for _ in range(warmup):
            ok, frame = cap.read()
            if ok and frame is not None:
                first = frame
        if first is None:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("摄像头无法读取画面")
            first = frame
        height, width = first.shape[:2]
        fps_ema = 0.0
        lat_ema = 0.0
        pending = first  # 复用预热阶段的最后一帧，避免浪费

        while True:
            if stop_event is not None and stop_event.is_set():
                break
            if pending is not None:
                frame = pending
                pending = None
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
            if mirror:
                frame = cv2.flip(frame, 1)
            if raw_frame_cb is not None:
                raw_frame_cb(frame)
            if session is not None:
                t0 = time.perf_counter()
                out = session.process(frame)
                latency = (time.perf_counter() - t0) * 1000.0
            else:
                out = frame
                latency = 0.0
            lat_ema = latency if lat_ema == 0 else lat_ema * 0.9 + latency * 0.1
            now = time.perf_counter()
            if stats["frames"] > 0:
                inst_fps = 1.0 / max(now - stats.get("_last", now), 1e-6)
                fps_ema = inst_fps if fps_ema == 0 else fps_ema * 0.9 + inst_fps * 0.1
            stats["_last"] = now
            stats["frames"] += 1
            stats["fps"] = fps_ema
            stats["latency_ms"] = lat_ema

            if output and writer is None:
                writer = open_writer(cfg, output, width, height, float(cam.get("fps", 30)))
            if writer is not None:
                writer.write(out)
            if on_frame is not None:
                on_frame(out)
            if show:
                disp = out.copy()
                if session is not None:
                    text = f"FPS {fps_ema:5.1f} | latency {lat_ema:5.1f} ms | press q/ESC to quit"
                else:
                    text = f"FPS {fps_ema:5.1f} | expression capture | press q/ESC to quit"
                cv2.putText(disp, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(disp, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 120), 1, cv2.LINE_AA)
                cv2.imshow(title, disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
            else:
                time.sleep(0.001)
        if writer is not None:
            writer.close()
            writer = None
    finally:
        if writer is not None:
            writer.abort()
        cap.release()
        if show:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
    stats.pop("_last", None)
    stats["output"] = output
    return stats


class CameraHub:
    """供 Web 服务使用：后台线程持续换脸，缓存最新 JPEG 帧（MJPEG 流）。"""

    def __init__(self, session: SwapSession, cfg: ConfigNode, show: bool = False):
        self.session = session
        self.cfg = cfg
        self.show = show
        self._latest: bytes | None = None
        self._frame_id = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = None
        self.stats = {"fps": 0.0, "latency_ms": 0.0}
        self._quality = int(cfg.camera.get("jpeg_quality", 85))

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="change_face-camera", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        def on_frame(frame_bgr) -> None:
            ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, self._quality])
            if ok:
                with self._lock:
                    self._latest = buf.tobytes()
                    self._frame_id += 1

        try:
            stats = run_webcam(self.session, self.cfg, output=None, show=self.show, stop_event=self._stop, on_frame=on_frame)
            self.stats = {"fps": stats.get("fps", 0.0), "latency_ms": stats.get("latency_ms", 0.0)}
        except Exception as exc:
            self.error = str(exc)
            print(f"[change_face] 摄像头线程异常：{exc}")

    def latest(self) -> tuple[int, bytes | None]:
        with self._lock:
            return self._frame_id, self._latest

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)

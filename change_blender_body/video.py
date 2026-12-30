"""视频读取（FFmpeg / OpenCV）与全身动作轨道提取。"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .body import BodyPoseExtractor
from .config import ConfigNode
from .model import BodyModel
from .track import BodyMotionTrack


@dataclass
class ProgressInfo:
    frame: int
    total: int
    fps: float
    elapsed: float
    percent: float


def resolve_executable(cfg: ConfigNode, name: str) -> str | None:
    """解析可执行文件：先看 paths.<name>，再查 PATH。"""
    val = (cfg.get("paths") or {}).get(name)
    if isinstance(val, str) and val:
        if "/" in val or "\\" in val:
            return val if Path(val).is_file() else None
        found = shutil.which(val)
        return found
    return shutil.which(name)


def probe_video(cfg: ConfigNode, input_path: str | Path) -> dict:
    """读取视频元信息：fps / width / height / frames / duration / has_audio。"""
    path = str(input_path)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if fps <= 0:
        fps = 30.0
    duration = frames / fps if frames > 0 else 0.0
    has_audio = False
    ffprobe = resolve_executable(cfg, "ffprobe")
    if ffprobe:
        try:
            out = subprocess.run(
                [ffprobe, "-v", "error", "-show_streams", "-of", "json", path],
                capture_output=True, text=True, timeout=30,
            )
            if out.returncode == 0:
                streams = json.loads(out.stdout or "{}").get("streams", [])
                has_audio = any(s.get("codec_type") == "audio" for s in streams)
        except Exception:
            pass
    return {
        "fps": fps,
        "width": width,
        "height": height,
        "frames": frames,
        "duration": duration,
        "has_audio": has_audio,
    }


class Cv2Reader:
    """OpenCV 逐帧读取（可指定起始帧）。"""

    def __init__(self, path: str | Path, start_frame: int = 0):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开视频：{path}")
        if start_frame > 0:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self) -> None:
        try:
            self.cap.release()
        except Exception:
            pass


class FFmpegReader:
    """FFmpeg 管道逐帧读取 BGR24（可指定起始时间与时长）。"""

    def __init__(self, ffmpeg: str, path: str | Path, width: int, height: int,
                 start_s: float = 0.0, duration: float | None = None):
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
        if start_s > 0:
            cmd += ["-ss", f"{start_s:.3f}"]
        if duration is not None and duration > 0:
            cmd += ["-t", f"{duration:.3f}"]
        # -fps_mode passthrough：避免 ffmpeg 按 r_frame_rate 把变帧率视频补帧成 CFR
        cmd += [
            "-i", str(path), "-an", "-fps_mode", "passthrough",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ]
        self.width = width
        self.height = height
        self._size = width * height * 3
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def read(self):
        buf = self._proc.stdout.read(self._size)
        if len(buf) < self._size:
            return None
        return np.frombuffer(buf, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()

    def release(self) -> None:
        try:
            if self._proc.poll() is None:
                self._proc.kill()
        except Exception:
            pass
        try:
            self._proc.stdout.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=5)
        except Exception:
            pass


def extract_body_track(
    cfg: ConfigNode,
    input_path: str | Path,
    start: float | None = None,
    end: float | None = None,
    progress_cb=None,
    model: BodyModel | None = None,
    extractor=None,
) -> BodyMotionTrack:
    """从视频文件（可截取 [start, end) 片段）提取完整动作 + 表情轨道。"""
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

    model = model or BodyModel()
    own_extractor = extractor is None
    extractor = extractor or BodyPoseExtractor(cfg, model)

    track = BodyMotionTrack(
        fps=fps,
        joint_names=list(model.joint_names),
        joint_parents=list(model.parents),
        expression_names=list(model.expression_names),
        source=str(input_path),
    )

    use_ffmpeg = bool((cfg.video or {}).get("use_ffmpeg", True)) and resolve_executable(cfg, "ffmpeg")
    if use_ffmpeg and width > 0 and height > 0:
        reader = FFmpegReader(resolve_executable(cfg, "ffmpeg"), input_path, width, height, start_s, duration)
    else:
        reader = Cv2Reader(input_path, start_frame)

    every = max(1, int((cfg.video or {}).get("progress_every", 5) or 1))
    t0 = time.time()
    last_cb = t0
    done = 0
    try:
        while True:
            frame = reader.read()
            if frame is None:
                break
            ts_ms = 1000.0 * (start_frame + done) / fps
            result = extractor.process(frame, ts_ms)
            track.append(result)
            done += 1
            if progress_cb and (done % every == 0):
                now = time.time()
                elapsed = now - t0
                if (now - last_cb) >= 0.25 or done >= total:
                    last_cb = now
                    # 变帧率视频按平均 fps 估算的总帧数可能偏小，这里动态跟随实际帧数
                    total_eff = max(total, done)
                    progress_cb(
                        ProgressInfo(
                            frame=done,
                            total=total_eff,
                            fps=done / elapsed if elapsed > 0 else 0.0,
                            elapsed=elapsed,
                            percent=100.0 * done / max(total_eff, 1),
                        )
                    )
    finally:
        reader.release()
        if own_extractor:
            extractor.close()
    # 变帧率/元数据不一致的视频：按实际解码帧数与片段时长修正轨道帧率
    actual_duration = (end_s - start_s) if end_s > 0 else total_duration
    if done > 0 and actual_duration and actual_duration > 0:
        track.fps = done / actual_duration
    return track

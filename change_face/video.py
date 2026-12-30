"""视频文件处理：解码 → 逐帧换脸 → 编码，优先使用 ffmpeg 管道（H.264 + 音频）。"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import ConfigNode
from .engine import SwapSession


class VideoCancelled(RuntimeError):
    """任务被用户取消。"""


@dataclass
class ProgressInfo:
    frame: int
    total: int
    fps: float
    elapsed: float
    percent: float

    def as_dict(self) -> dict:
        return asdict(self)


def resolve_executable(cfg: ConfigNode, key: str) -> str | None:
    """解析 ffmpeg/ffprobe 可执行文件路径，找不到返回 None。"""
    value = str(cfg.paths.get(key, key) or key)
    found = shutil.which(value)
    if found:
        return found
    if Path(value).is_file():
        return value
    return None


def probe_video(cfg: ConfigNode, path: str | Path) -> dict:
    """读取视频元信息：帧率、宽高、总帧数、时长、是否含音轨。"""
    fps = 0.0
    width = 0
    height = 0
    frames = 0
    duration = 0.0
    cap = cv2.VideoCapture(str(path))
    if cap.isOpened():
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if fps <= 0:
            fps = 30.0
        duration = (frames / fps) if frames > 0 else 0.0
    else:
        cap.release()

    has_audio = False
    ffprobe = resolve_executable(cfg, "ffprobe")
    if ffprobe:
        try:
            out = subprocess.run(
                [ffprobe, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
                capture_output=True, text=True, timeout=20,
            )
            has_audio = bool(out.stdout.strip())
        except Exception:
            has_audio = False

    if width <= 0 or height <= 0 or duration <= 0:
        # OpenCV 读不到（或某些容器缺少帧数/时长）时回退 ffprobe
        if ffprobe:
            try:
                out = subprocess.run(
                    [
                        ffprobe, "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
                        "-show_entries", "format=duration",
                        "-of", "default=noprint_wrappers=1", str(path),
                    ],
                    capture_output=True, text=True, timeout=20,
                )
                kv: dict[str, float] = {}
                for line in out.stdout.splitlines():
                    if "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    kv[k.strip()] = v.strip()
                width = width or int(float(kv.get("width", 0) or 0))
                height = height or int(float(kv.get("height", 0) or 0))
                raw_fps = kv.get("r_frame_rate", "0/1")
                num, _, den = raw_fps.partition("/")
                parsed_fps = float(num) / float(den or 1) if float(den or 1) != 0 else 0.0
                fps = fps if fps > 0 else (parsed_fps or 30.0)
                for key in ("duration",):
                    val = kv.get(key)
                    if val and val != "N/A":
                        duration = duration or float(val)
                nb = kv.get("nb_frames")
                if not frames and nb and nb != "N/A":
                    frames = int(float(nb))
            except Exception:
                pass

    if width <= 0 or height <= 0:
        raise RuntimeError(f"无法打开视频文件：{path}")
    if fps <= 0:
        fps = 30.0
    if duration <= 0 and frames > 0:
        duration = frames / fps
    return {
        "fps": float(fps),
        "width": int(width),
        "height": int(height),
        "frames": int(frames),
        "duration": float(duration),
        "has_audio": has_audio,
    }


class _StderrDrain(threading.Thread):
    """后台读取子进程 stderr，避免管道写满阻塞。"""

    def __init__(self, stream):
        super().__init__(daemon=True)
        self._stream = stream
        self.text = ""
        self.start()

    def run(self) -> None:
        try:
            self.text = self._stream.read().decode("utf-8", errors="replace")
        except Exception:
            pass


class FFmpegReader:
    """通过 ffmpeg 管道解码为 BGR 原始帧，可精确截取 [start, start+duration)。"""

    def __init__(self, ffmpeg: str, path: str | Path, width: int, height: int, start: float = 0.0, duration: float | None = None):
        self.width, self.height = width, height
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin"]
        if start and start > 0:
            cmd += ["-ss", f"{start:.6f}"]
        if duration and duration > 0:
            cmd += ["-t", f"{duration:.6f}"]
        cmd += ["-i", str(path), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._drain = _StderrDrain(self.proc.stderr)
        self._frame_bytes = width * height * 3

    def read(self) -> np.ndarray | None:
        buf = bytearray()
        stream = self.proc.stdout
        while len(buf) < self._frame_bytes:
            chunk = stream.read(self._frame_bytes - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return np.frombuffer(bytes(buf), dtype=np.uint8).reshape(self.height, self.width, 3)

    def release(self) -> None:
        try:
            if self.proc.stdout:
                self.proc.stdout.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


class Cv2Reader:
    """OpenCV 解码回退实现。"""

    def __init__(self, path: str | Path, start_frame: int):
        self.cap = cv2.VideoCapture(str(path))
        if start_frame > 0:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    def read(self) -> np.ndarray | None:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        return frame

    def release(self) -> None:
        self.cap.release()


class FFmpegWriter:
    """通过 ffmpeg 管道编码 H.264，可选混入原视频音轨。"""

    def __init__(
        self,
        cfg: ConfigNode,
        output_path: str | Path,
        width: int,
        height: int,
        fps: float,
        audio_source: str | Path | None = None,
        start: float = 0.0,
        duration: float | None = None,
    ):
        vcfg = cfg.video
        ffmpeg = resolve_executable(cfg, "ffmpeg")
        if not ffmpeg:
            raise RuntimeError("未找到 ffmpeg")
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
        ]
        use_audio = audio_source is not None and bool(vcfg.get("keep_audio", True))
        if use_audio:
            if start and start > 0:
                cmd += ["-ss", f"{start:.6f}"]
            if duration and duration > 0:
                cmd += ["-t", f"{duration:.6f}"]
            cmd += ["-i", str(audio_source)]
        cmd += ["-map", "0:v:0"]
        if use_audio:
            cmd += ["-map", "1:a:0?"]
        cmd += [
            "-c:v", "libx264",
            "-preset", str(vcfg.get("ffmpeg_preset", "medium")),
            "-crf", str(vcfg.get("ffmpeg_crf", 18)),
            "-pix_fmt", "yuv420p",
        ]
        if use_audio:
            cmd += ["-c:a", "aac", "-b:a", "128k", "-shortest"]
        cmd += ["-movflags", "+faststart", str(output_path)]
        self.output_path = str(output_path)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    def write(self, frame_bgr: np.ndarray) -> None:
        self.proc.stdin.write(frame_bgr.tobytes())

    def close(self) -> None:
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
        err = b""
        try:
            _, err = self.proc.communicate(timeout=60)
        except Exception:
            self.proc.kill()
        if self.proc.returncode != 0:
            raise RuntimeError(f"ffmpeg 编码失败：{err.decode('utf-8', errors='replace')[:500]}")

    def abort(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


class Cv2Writer:
    """OpenCV VideoWriter 回退实现。"""

    def __init__(self, cfg: ConfigNode, output_path: str | Path, width: int, height: int, fps: float):
        codec = str(cfg.video.get("fallback_codec", "mp4v"))[:4].ljust(4)
        self.writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*codec), float(fps), (width, height))
        if not self.writer.isOpened():
            raise RuntimeError(f"OpenCV 无法创建输出视频：{output_path}")

    def write(self, frame_bgr: np.ndarray) -> None:
        self.writer.write(frame_bgr)

    def close(self) -> None:
        self.writer.release()

    def abort(self) -> None:
        self.writer.release()


def open_writer(
    cfg: ConfigNode,
    output_path: str | Path,
    width: int,
    height: int,
    fps: float,
    audio_source: str | Path | None = None,
    start: float = 0.0,
    duration: float | None = None,
):
    """按配置创建视频写入器，优先 ffmpeg，失败回退 OpenCV。"""
    if bool(cfg.video.get("use_ffmpeg", True)) and resolve_executable(cfg, "ffmpeg"):
        try:
            return FFmpegWriter(cfg, output_path, width, height, fps, audio_source=audio_source, start=start, duration=duration)
        except Exception as exc:
            print(f"[change_face] 警告：ffmpeg 写入器初始化失败，回退 OpenCV：{exc}")
    return Cv2Writer(cfg, output_path, width, height, fps)


def run_video_job(
    session: SwapSession,
    input_path: str | Path,
    output_path: str | Path,
    cfg: ConfigNode,
    start: float | None = None,
    end: float | None = None,
    progress_cb=None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """处理视频 [start, end) 片段并写出新视频，返回统计信息。"""
    t_all = time.time()
    meta = probe_video(cfg, input_path)
    fps = meta["fps"]
    width, height = meta["width"], meta["height"]
    if width <= 0 or height <= 0:
        raise RuntimeError(f"读取视频分辨率失败：{input_path}")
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

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    use_ffmpeg = bool(cfg.video.get("use_ffmpeg", True)) and resolve_executable(cfg, "ffmpeg")
    ffmpeg = resolve_executable(cfg, "ffmpeg") if use_ffmpeg else None

    reader = FFmpegReader(ffmpeg, input_path, width, height, start_s, duration) if use_ffmpeg else Cv2Reader(input_path, start_frame)
    audio_source = input_path if meta["has_audio"] else None
    if audio_source is not None and not bool(cfg.video.get("keep_audio", True)):
        audio_source = None
    writer = None
    try:
        writer = open_writer(cfg, output_path, width, height, fps, audio_source=audio_source, start=start_s, duration=duration)
        done = 0
        t0 = time.time()
        last_cb = t0
        every = max(1, int(cfg.video.get("progress_every", 5) or 1))
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise VideoCancelled("任务已取消")
            frame = reader.read()
            if frame is None:
                break
            out = session.process(frame)
            writer.write(out)
            done += 1
            now = time.time()
            if progress_cb is not None and (done % every == 0 or now - last_cb > 0.25):
                last_cb = now
                elapsed = now - t0
                progress_cb(
                    ProgressInfo(
                        frame=done,
                        total=max(total, done),
                        fps=done / max(elapsed, 1e-6),
                        elapsed=elapsed,
                        percent=min(100.0, 100.0 * done / max(total, done)),
                    )
                )
        writer.close()
        writer = None
    except Exception:
        if writer is not None:
            writer.abort()
        raise
    finally:
        reader.release()

    elapsed = time.time() - t_all
    result = {
        "output_path": str(output_path),
        "frames": done,
        "elapsed": elapsed,
        "speed_fps": done / max(elapsed, 1e-6),
        "width": width,
        "height": height,
        "fps": fps,
        "start": start_s,
        "end": end_s if end_s > 0 else total_duration,
    }
    if progress_cb is not None:
        progress_cb(ProgressInfo(frame=done, total=max(total, done), fps=result["speed_fps"], elapsed=elapsed, percent=100.0))
    return result

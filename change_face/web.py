"""Web UI 与 HTTP/WebSocket 服务（aiohttp）。"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from aiohttp import WSMsgType, web

from .config import ConfigNode, ensure_output_dir
from .engine import FaceSwapEngine
from .video import ProgressInfo, VideoCancelled, run_video_job

STATIC_DIR = Path(__file__).resolve().parent / "static"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts", ".flv"}


@dataclass
class Job:
    id: str
    filename: str
    status: str = "queued"
    message: str = "排队中"
    progress: dict = field(default_factory=dict)
    output_path: str | None = None
    error: str | None = None
    stats: dict | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)


class JobManager:
    def __init__(self, slots: int = 1):
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(slots)), thread_name_prefix="change_face-job")
        self._jobs: dict[str, Job] = {}

    def create(self, filename: str) -> Job:
        job = Job(id=uuid.uuid4().hex, filename=filename)
        self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def start(self, job: Job, work) -> None:
        def runner() -> None:
            job.status = "running"
            job.message = "处理中"
            job.started_at = time.time()

            def progress_cb(info: ProgressInfo) -> None:
                job.progress = info.as_dict()
                job.message = f"已处理 {info.frame}/{info.total} 帧"

            try:
                result = work(progress_cb, job.cancel_event)
                job.output_path = result["output_path"]
                job.stats = result
                job.status = "done"
                job.message = "完成"
                job.progress = dict(job.progress or {}, percent=100.0)
            except VideoCancelled as exc:
                job.status = "cancelled"
                job.message = str(exc)
            except Exception as exc:  # noqa: BLE001
                job.status = "error"
                job.error = str(exc)
                job.message = f"失败：{exc}"
            finally:
                job.finished_at = time.time()

        self._executor.submit(runner)

    def to_dict(self, job: Job) -> dict:
        return {
            "id": job.id,
            "filename": job.filename,
            "status": job.status,
            "message": job.message,
            "progress": job.progress,
            "error": job.error,
            "stats": job.stats,
            "result_url": f"/api/jobs/{job.id}/result" if job.status == "done" else None,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
        }


class UploadedSources:
    """用户上传的自定义源脸（内存中保存源脸身份向量与预览信息）。"""

    def __init__(self):
        self.items: dict[str, dict] = {}

    def add(self, filename: str, latent: np.ndarray) -> str:
        sid = "upload:" + uuid.uuid4().hex[:12]
        self.items[sid] = {"name": filename, "latent": latent}
        return sid

    def get(self, sid: str) -> dict | None:
        return self.items.get(sid)


def list_sample_images(cfg: ConfigNode) -> list[dict]:
    samples_dir = Path(cfg.paths.source_samples_dir)
    if not samples_dir.is_dir():
        return []
    items = []
    for p in sorted(samples_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            items.append({"id": f"sample:{p.name}", "name": p.name, "url": f"/api/sample/{quote(p.name)}"})
    return items


def create_app(engine: FaceSwapEngine, cfg: ConfigNode, camera_hub=None) -> web.Application:
    app = web.Application(client_max_size=max(16, int(cfg.web.get("max_upload_mb", 2048)) + 16) * 1024 * 1024)
    jobs = JobManager(int(cfg.web.get("job_slots", 1)))
    uploads = UploadedSources()
    samples_dir = Path(cfg.paths.source_samples_dir)
    upload_dir = ensure_output_dir(cfg, ".uploads")
    result_dir = ensure_output_dir(cfg, "results")
    sample_latents: dict[str, np.ndarray] = {}

    def resolve_source(source_id: str | None) -> np.ndarray:
        if not source_id:
            raise ValueError("未选择源脸")
        if source_id.startswith("sample:"):
            name = source_id.split(":", 1)[1]
            if not name or Path(name).name != name:
                raise ValueError("非法的示例源脸名称")
            path = samples_dir / name
            if not path.is_file():
                raise ValueError(f"示例源脸不存在：{name}")
            if source_id not in sample_latents:
                sample_latents[source_id] = engine.latent_from_file(path)
            return sample_latents[source_id]
        item = uploads.get(source_id)
        if item is None:
            raise ValueError("源脸不存在或服务已重启，请重新选择")
        return item["latent"]

    async def index(_request):
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        return web.Response(text=html, content_type="text/html", charset="utf-8")

    async def api_health(_request):
        return web.json_response(
            {
                "status": "ok",
                "providers": engine.providers,
                "cuda_active": engine.cuda_active,
                "camera_enabled": camera_hub is not None,
                "camera_error": getattr(camera_hub, "error", None) if camera_hub is not None else None,
                "camera_stats": getattr(camera_hub, "stats", None) if camera_hub is not None else None,
                "config_path": cfg._meta.config_path,
                "samples": list_sample_images(cfg),
            }
        )

    async def api_sources(_request):
        return web.json_response({"samples": list_sample_images(cfg)})

    async def api_sample(request):
        name = request.match_info["name"]
        if not name or Path(name).name != name:
            raise web.HTTPNotFound()
        path = samples_dir / name
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def api_upload_source(request):
        max_bytes = 32 * 1024 * 1024
        reader = await request.multipart()
        filename = "source.png"
        data = None
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "image":
                filename = part.filename or filename
                data = await part.read(decode=False)
                if len(data) > max_bytes:
                    return web.json_response({"error": "源脸图片过大"}, status=413)
        if not data:
            return web.json_response({"error": "缺少 image 字段"}, status=400)
        ext = Path(filename).suffix.lower()
        if ext not in IMAGE_EXTS:
            ext = ".png"
        path = upload_dir / f"source_{uuid.uuid4().hex[:10]}{ext}"
        path.write_bytes(data)
        loop = asyncio.get_running_loop()
        try:
            latent = await loop.run_in_executor(None, engine.latent_from_file, str(path))
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"error": str(exc)}, status=400)
        sid = uploads.add(filename, latent)
        return web.json_response({"id": sid, "name": filename})

    async def api_video(request):
        if not request.content_type.startswith("multipart/"):
            return web.json_response({"error": "需要 multipart/form-data 上传"}, status=400)
        max_bytes = int(cfg.web.get("max_upload_mb", 2048)) * 1024 * 1024
        reader = await request.multipart()
        source_id = None
        start_raw = ""
        end_raw = ""
        video_path = None
        video_name = "video.mp4"
        size = 0
        try:
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name == "source_id":
                    source_id = (await part.text()).strip()
                elif part.name == "start":
                    start_raw = (await part.text()).strip()
                elif part.name == "end":
                    end_raw = (await part.text()).strip()
                elif part.name == "video":
                    video_name = part.filename or video_name
                    ext = Path(video_name).suffix.lower()
                    if ext not in VIDEO_EXTS:
                        return web.json_response({"error": f"不支持的视频格式：{ext}"}, status=400)
                    video_path = upload_dir / f"video_{uuid.uuid4().hex[:10]}{ext}"
                    with open(video_path, "wb") as f:
                        while True:
                            chunk = await part.read_chunk(1024 * 1024)
                            if not chunk:
                                break
                            size += len(chunk)
                            if size > max_bytes:
                                return web.json_response({"error": "视频文件超过大小限制"}, status=413)
                            f.write(chunk)
        except web.HTTPException:
            raise
        if video_path is None:
            return web.json_response({"error": "缺少 video 字段"}, status=400)

        def parse_time(raw: str):
            raw = (raw or "").strip()
            if not raw:
                return None
            try:
                return float(raw)
            except ValueError as exc:
                raise ValueError(f"时间格式错误：{raw}") from exc

        try:
            start_s = parse_time(start_raw)
            end_s = parse_time(end_raw)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        if start_s is not None and start_s < 0:
            start_s = 0.0
        if end_s is not None and end_s <= 0:
            end_s = None
        if start_s is not None and end_s is not None and end_s <= start_s:
            return web.json_response({"error": "结束时间必须大于开始时间"}, status=400)
        if not source_id:
            return web.json_response({"error": "未选择源脸"}, status=400)

        # 提前校验源脸是否可用
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, resolve_source, source_id)
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"error": str(exc)}, status=400)

        job = jobs.create(video_name)
        out_path = result_dir / f"{Path(video_name).stem}_{job.id[:8]}_swapped.mp4"

        def work(progress_cb, cancel_event):
            latent = resolve_source(source_id)
            session = engine.create_swap_session(latent)
            return run_video_job(
                session, video_path, out_path, cfg, start=start_s, end=end_s,
                progress_cb=progress_cb, cancel_event=cancel_event,
            )

        jobs.start(job, work)
        return web.json_response({"job_id": job.id})

    async def api_job(request):
        job = jobs.get(request.match_info["id"])
        if job is None:
            return web.json_response({"error": "任务不存在"}, status=404)
        return web.json_response(jobs.to_dict(job))

    async def api_job_cancel(request):
        job = jobs.get(request.match_info["id"])
        if job is None:
            return web.json_response({"error": "任务不存在"}, status=404)
        job.cancel_event.set()
        return web.json_response({"ok": True})

    async def api_job_result(request):
        job = jobs.get(request.match_info["id"])
        if job is None:
            return web.json_response({"error": "任务不存在"}, status=404)
        if job.status != "done" or not job.output_path or not Path(job.output_path).is_file():
            return web.json_response({"error": "结果尚未生成"}, status=404)
        stem = Path(job.filename).stem
        return web.FileResponse(
            job.output_path,
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(stem)}_swapped.mp4"},
        )

    async def ws_swap(request):
        ws = web.WebSocketResponse(max_msg_size=32 * 1024 * 1024, heartbeat=30)
        await ws.prepare(request)
        session = None
        frame_lock = asyncio.Lock()
        loop = asyncio.get_running_loop()
        quality = int(cfg.web.get("jpeg_quality", 82))

        def handle_binary(payload: bytes) -> bytes:
            arr = np.frombuffer(payload, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("无法解码浏览器上传的视频帧")
            out = session.process(frame)
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise RuntimeError("JPEG 编码失败")
            return buf.tobytes()

        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                except json.JSONDecodeError:
                    await ws.send_json({"type": "error", "message": "消息格式错误"})
                    continue
                if data.get("type") == "source":
                    try:
                        latent = await loop.run_in_executor(None, resolve_source, data.get("source_id"))
                        session = engine.create_swap_session(latent)
                        await ws.send_json(
                            {
                                "type": "ready",
                                "source": data.get("source_id"),
                                "max_frame_width": int(cfg.web.get("max_frame_width", 640)),
                                "jpeg_quality": quality,
                            }
                        )
                    except Exception as exc:  # noqa: BLE001
                        session = None
                        await ws.send_json({"type": "error", "message": str(exc)})
            elif msg.type == WSMsgType.BINARY:
                if session is None:
                    await ws.send_json({"type": "error", "message": "尚未设置源脸"})
                    continue
                try:
                    async with frame_lock:
                        jpeg = await loop.run_in_executor(None, handle_binary, msg.data)
                    await ws.send_bytes(jpeg)
                except Exception as exc:  # noqa: BLE001
                    await ws.send_json({"type": "error", "message": str(exc)})
            elif msg.type == WSMsgType.ERROR:
                break
        return ws

    async def api_camera_mjpeg(request):
        if camera_hub is None:
            raise web.HTTPNotFound(text="服务端摄像头未启用：请使用 change_face web --camera")
        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "multipart/x-mixed-replace; boundary=frame",
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Connection": "close",
            },
        )
        await resp.prepare(request)
        last_id = -1
        try:
            while True:
                frame_id, jpeg = camera_hub.latest()
                if jpeg is not None and frame_id != last_id:
                    last_id = frame_id
                    await resp.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpeg)).encode()
                        + b"\r\n\r\n"
                        + jpeg
                        + b"\r\n"
                    )
                await asyncio.sleep(1.0 / 60.0)
        except (asyncio.CancelledError, ConnectionResetError, RuntimeError):
            pass
        return resp

    async def on_shutdown(_app):
        if camera_hub is not None:
            camera_hub.stop()

    app.router.add_get("/", index)
    app.router.add_get("/api/health", api_health)
    app.router.add_get("/api/sources", api_sources)
    app.router.add_get("/api/sample/{name}", api_sample)
    app.router.add_post("/api/source", api_upload_source)
    app.router.add_post("/api/video", api_video)
    app.router.add_get("/api/jobs/{id}", api_job)
    app.router.add_post("/api/jobs/{id}/cancel", api_job_cancel)
    app.router.add_get("/api/jobs/{id}/result", api_job_result)
    app.router.add_get("/api/camera.mjpeg", api_camera_mjpeg)
    app.router.add_get("/ws/swap", ws_swap)
    app.on_shutdown.append(on_shutdown)
    return app


def run_server(engine: FaceSwapEngine, cfg: ConfigNode, camera_hub=None) -> None:
    host = str(cfg.web.get("host", "127.0.0.1"))
    port = int(cfg.web.get("port", 7860))
    app = create_app(engine, cfg, camera_hub=camera_hub)
    url = f"http://{host}:{port}/"
    print(f"[change_face] Web UI: {url}")
    print("[change_face] Providers:", engine.providers)
    if bool(cfg.web.get("open_browser", False)):
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    web.run_app(app, host=host, port=port, print=None)

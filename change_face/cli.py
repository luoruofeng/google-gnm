"""命令行入口：change_face video / webcam / web / doctor / config / download-models。"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import yaml

from .config import ConfigNode, ensure_output_dir, load_config, snapshot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="change_face",
        description="换脸工具：视频文件换脸 / 摄像头实时换脸 / Web UI（ONNX Runtime + CUDA 加速）",
    )
    parser.add_argument("--config", "-c", default=None, help="配置文件路径（默认读取当前目录或项目根目录的 change_face.yaml，可用环境变量 CHANGE_FACE_CONFIG 指定）")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE", help="临时覆盖配置项，例如 --set web.port=8000")
    sub = parser.add_subparsers(dest="command", required=True)

    p_video = sub.add_parser("video", help="对视频文件换脸并保存为新的视频（可同时把表情迁移到 Blender 人物）")
    p_video.add_argument("--source", "-s", default=None, help="源脸图片路径（换成这张脸）；与 --blender 至少提供一个")
    p_video.add_argument("--input", "-i", required=True, help="输入视频路径")
    p_video.add_argument("--output", "-o", default=None, help="输出视频路径（默认写入 outputs/ 目录）")
    p_video.add_argument("--blender", "--character", dest="blender", default=None, help="Blender 人物文件（.blend）：把视频中人物的面部表情迁移到该 3D 人物并生成关键帧时间轴")
    p_video.add_argument("--blend-output", default=None, help="输出的带动画 .blend 路径（默认写入 outputs/ 目录）")
    p_video.add_argument("--profile", choices=("auto", "rain", "shape_keys", "bones"), default=None, help="Blender 驱动方式：auto 自动识别 / rain（Rain v3）/ shape_keys（ARKit 形态键）/ bones（面部骨骼）")
    p_video.add_argument("--gain", type=float, default=None, help="表情强度缩放（覆盖配置 expression.gain）")
    p_video.add_argument("--mapping", default=None, help="手动骨骼通道映射 JSON 文件（profile=bones 时使用，覆盖配置 expression.mapping）")
    p_video.add_argument("--start", type=float, default=None, help="起始时间（秒），例如 46")
    p_video.add_argument("--end", type=float, default=None, help="结束时间（秒），例如 59")
    p_video.add_argument("--no-audio", action="store_true", help="不保留原视频音轨")

    p_cam = sub.add_parser("webcam", help="摄像头实时换脸（可同时把表情实时采集迁移到 Blender 人物）")
    p_cam.add_argument("--source", "-s", default=None, help="源脸图片路径（换成这张脸）；与 --blender 至少提供一个")
    p_cam.add_argument("--output", "-o", default=None, help="可选：同时录制为视频文件")
    p_cam.add_argument("--blender", "--character", dest="blender", default=None, help="Blender 人物文件（.blend）：实时采集摄像头人物表情并在退出时生成带动画时间轴的 .blend")
    p_cam.add_argument("--blend-output", default=None, help="输出的带动画 .blend 路径（默认写入 outputs/ 目录）")
    p_cam.add_argument("--profile", choices=("auto", "rain", "shape_keys", "bones"), default=None, help="Blender 驱动方式：auto / rain / shape_keys / bones")
    p_cam.add_argument("--gain", type=float, default=None, help="表情强度缩放（覆盖配置 expression.gain）")
    p_cam.add_argument("--mapping", default=None, help="手动骨骼通道映射 JSON 文件（profile=bones 时使用）")
    p_cam.add_argument("--camera", type=int, default=None, help="摄像头编号（默认取配置 camera.index）")
    mode = p_cam.add_mutually_exclusive_group()
    mode.add_argument("--show", dest="show", action="store_true", default=None, help="弹出预览窗口（按 q/ESC 退出）")
    mode.add_argument("--no-show", dest="show", action="store_false", help="不弹窗（便于后台/无显示环境运行）")

    p_web = sub.add_parser("web", help="启动 Web UI（视频换脸 / 浏览器摄像头实时换脸 / 服务端摄像头 MJPEG 流）")
    p_web.add_argument("--source", "-s", default=None, help="服务端摄像头换脸使用的源脸图片（--camera 时使用，默认取示例目录第一张）")
    p_web.add_argument("--host", default=None, help="监听地址（默认取配置 web.host）")
    p_web.add_argument("--port", type=int, default=None, help="监听端口（默认取配置 web.port）")
    p_web.add_argument("--camera", action="store_true", default=None, help="同时开启服务端摄像头 MJPEG 视频流")
    p_web.add_argument("--show", action="store_true", default=False, help="服务端摄像头处理时弹出本地预览窗口")
    mode_web = p_web.add_mutually_exclusive_group()
    mode_web.add_argument("--open", dest="open", action="store_true", default=None, help="启动后自动打开浏览器")
    mode_web.add_argument("--no-open", dest="open", action="store_false", help="不自动打开浏览器")

    p_doctor = sub.add_parser("doctor", help="检查配置、模型、运行后端与硬件环境")
    p_doctor.add_argument("--no-camera", action="store_true", help="跳过摄像头检测")

    sub.add_parser("config", help="打印生效后的完整配置")

    sub.add_parser("download-models", help="按配置中的模型地址下载并解压模型")
    return parser


def print_providers(engine) -> None:
    for label, providers in engine.providers.items():
        print(f"[change_face] {label} providers: {providers}")
    print(f"[change_face] CUDA 加速: {'已启用' if engine.cuda_active else '未启用（使用 CPU/DirectML）'}")


def _apply_common_args(cfg: ConfigNode, args) -> ConfigNode:
    if getattr(args, "camera", None) is not None and args.command in ("webcam", "web"):
        if args.command == "webcam":
            cfg.camera["index"] = int(args.camera)
    if getattr(args, "no_audio", False):
        cfg.video["keep_audio"] = False
    if getattr(args, "host", None):
        cfg.web["host"] = args.host
    if getattr(args, "port", None) is not None:
        cfg.web["port"] = int(args.port)
    if getattr(args, "open", None) is not None:
        cfg.web["open_browser"] = bool(args.open)
    if getattr(args, "camera", None) and args.command == "web":
        cfg.web["camera_enabled"] = True
    if getattr(args, "profile", None):
        cfg.expression["profile"] = args.profile
    if getattr(args, "gain", None) is not None:
        cfg.expression["gain"] = float(args.gain)
    if getattr(args, "mapping", None):
        import json

        mapping_path = Path(args.mapping).expanduser()
        if not mapping_path.is_file():
            raise FileNotFoundError(f"映射文件不存在：{mapping_path}")
        data = json.loads(mapping_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("映射文件必须是 JSON 对象：{ARKit名: [{bone, property, index, scale}]}")
        cfg.expression["mapping"] = data
    return cfg


def default_output_path(cfg: ConfigNode, input_path: str | Path, tag: str = "swapped") -> Path:
    out_dir = ensure_output_dir(cfg)
    stem = Path(input_path).stem
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return out_dir / f"{stem}_{stamp}_{tag}.mp4"


def _progress_callback(label: str = "进度"):
    state = {"last_len": 0}

    def on_progress(info) -> None:
        eta = (info.total - info.frame) / info.fps if info.fps > 0 and info.total > 0 else 0.0
        text = (
            f"\r[change_face] {label} {info.frame}/{info.total} "
            f"({info.percent:5.1f}%)  速度 {info.fps:6.1f} FPS  耗时 {info.elapsed:6.1f}s  剩余约 {eta:5.1f}s"
        )
        pad = " " * max(0, state["last_len"] - len(text))
        state["last_len"] = len(text)
        sys.stdout.write(text + pad)
        sys.stdout.flush()

    return on_progress


def _print_blend_result(summary: dict, blend_out: str | Path) -> None:
    print(
        f"[change_face] Blender 表情动画完成：目标 {summary.get('target')}（{summary.get('profile')}），"
        f"写入 {summary.get('channels_written', 0)} 条通道，"
        f"帧范围 {summary.get('frame_start')}~{summary.get('frame_end')} @ {float(summary.get('fps') or 0):.2f} FPS"
    )
    warnings = summary.get("warnings") or []
    for w in warnings:
        print(f"[change_face] 提示：{w}")
    if summary.get("profile") == "bones" and len(warnings) == 0:
        print("[change_face] 提示：bones profile 的效果取决于骨架的骨骼轴向与命名，建议在 Blender 中检查动画")
    print(f"[change_face] Blender 输出：{summary.get('output') or blend_out}")


def cmd_video(cfg: ConfigNode, args) -> int:
    from .video import run_video_job

    in_path = Path(args.input).expanduser()
    if not in_path.is_file():
        raise FileNotFoundError(f"输入视频不存在：{in_path}")
    if not args.source and not args.blender:
        raise ValueError("至少提供 --source（换脸）或 --blender（表情迁移到 Blender 人物）之一")
    src_path = Path(args.source).expanduser() if args.source else None
    blender_path = Path(args.blender).expanduser() if args.blender else None
    if src_path is not None and not src_path.is_file():
        raise FileNotFoundError(f"源脸图片不存在：{src_path}")
    if blender_path is not None and not blender_path.is_file():
        raise FileNotFoundError(f"Blender 人物文件不存在：{blender_path}")

    if args.start is not None or args.end is not None:
        print(f"[change_face] 片段：{args.start if args.start is not None else 0} s ~ {args.end if args.end is not None else '结尾'}")

    video_out = None
    if src_path is not None:
        from .engine import FaceSwapEngine

        out_path = Path(args.output).expanduser() if args.output else default_output_path(cfg, in_path)
        engine = FaceSwapEngine(cfg)
        print_providers(engine)
        latent = engine.latent_from_file(src_path)
        session = engine.create_swap_session(latent)
        print(f"[change_face] 源脸：{src_path}")
        print(f"[change_face] 输入：{in_path}  输出：{out_path}")
        result = run_video_job(
            session, in_path, out_path, cfg, start=args.start, end=args.end, progress_cb=_progress_callback("进度")
        )
        print()
        print(
            f"[change_face] 换脸完成：{result['frames']} 帧，耗时 {result['elapsed']:.1f}s，"
            f"平均 {result['speed_fps']:.1f} FPS，分辨率 {result['width']}x{result['height']}，帧率 {result['fps']:.2f}"
        )
        print(f"[change_face] 视频输出文件：{result['output_path']}")
        video_out = result["output_path"]
    else:
        print("[change_face] 仅表情迁移模式（未指定 --source，不执行换脸）")

    if blender_path is not None:
        from .blender import apply_expression_to_blend, default_blend_output_path
        from .expressions import extract_expressions_from_video

        print(f"[change_face] 表情提取：{in_path}")
        t_extract = time.time()
        track = extract_expressions_from_video(
            cfg, in_path, start=args.start, end=args.end, progress_cb=_progress_callback("表情提取")
        )
        print()
        print(
            f"[change_face] 表情提取完成：{track.num_frames} 帧（检测到人脸 {track.num_detected} 帧），"
            f"帧率 {track.fps:.2f}，耗时 {time.time() - t_extract:.1f}s"
        )
        if track.num_frames == 0:
            raise RuntimeError("视频中没有可用的帧，无法生成表情动画")

        if args.blend_output:
            blend_out = Path(args.blend_output).expanduser()
        elif src_path is None and args.output and str(args.output).lower().endswith(".blend"):
            blend_out = Path(args.output).expanduser()
        else:
            blend_out = default_blend_output_path(cfg, blender_path, source=in_path)
        print(f"[change_face] Blender 人物：{blender_path}  输出：{blend_out}")
        summary = apply_expression_to_blend(
            cfg, track, blender_path, blend_out, profile=args.profile or "auto"
        )
        _print_blend_result(summary, blend_out)
    return 0


def cmd_webcam(cfg: ConfigNode, args) -> int:
    from .webcam import run_webcam

    if not args.source and not args.blender:
        raise ValueError("至少提供 --source（实时换脸）或 --blender（表情迁移到 Blender 人物）之一")
    src_path = Path(args.source).expanduser() if args.source else None
    blender_path = Path(args.blender).expanduser() if args.blender else None
    if src_path is not None and not src_path.is_file():
        raise FileNotFoundError(f"源脸图片不存在：{src_path}")
    if blender_path is not None and not blender_path.is_file():
        raise FileNotFoundError(f"Blender 人物文件不存在：{blender_path}")

    output = str(Path(args.output).expanduser()) if args.output else None
    session = None
    if src_path is not None:
        from .engine import FaceSwapEngine

        engine = FaceSwapEngine(cfg)
        print_providers(engine)
        latent = engine.latent_from_file(src_path)
        session = engine.create_swap_session(latent)
        print(f"[change_face] 摄像头实时换脸，源脸：{src_path}")
    else:
        print("[change_face] 仅表情采集模式（未指定 --source，不执行换脸）")
    if output:
        print(f"[change_face] 同时录制到：{output}")

    collector = None
    if blender_path is not None:
        from .expressions import WebcamExpressionCollector

        collector = WebcamExpressionCollector(cfg)
        print(f"[change_face] 实时表情采集已开启，退出后将写入 Blender 人物：{blender_path}")

    def on_raw_frame(frame) -> None:
        if collector is not None:
            collector.feed(frame)

    if args.show is False or (args.show is None and not bool(cfg.camera.get("show", True))):
        print("[change_face] 不弹窗模式，按 Ctrl+C 结束")
    else:
        print("[change_face] 预览窗口中按 q / ESC 退出")

    stats = None
    interrupted = False
    try:
        stats = run_webcam(
            session, cfg, output=output, show=args.show, raw_frame_cb=on_raw_frame if collector is not None else None
        )
    except KeyboardInterrupt:
        interrupted = True
        print("\n[change_face] 已中断")
    if stats is not None:
        if session is not None:
            print(
                f"[change_face] 结束：共 {stats['frames']} 帧，平均 {stats['fps']:.1f} FPS，"
                f"平均换脸耗时 {stats['latency_ms']:.1f} ms"
            )
        else:
            print(f"[change_face] 结束：共 {stats['frames']} 帧，平均 {stats['fps']:.1f} FPS")
        if stats.get("output"):
            print(f"[change_face] 录制文件：{stats['output']}")

    if collector is not None:
        from .blender import apply_expression_to_blend, default_blend_output_path

        measured = None
        if stats is not None and stats.get("frames", 0) > 1 and stats.get("fps", 0) > 1:
            measured = float(stats["fps"])
        track = collector.finish(measured_fps=measured)
        if track.num_frames == 0:
            print("[change_face] 未采集到任何帧，跳过 Blender 动画生成")
        else:
            blend_out = (
                Path(args.blend_output).expanduser()
                if args.blend_output
                else default_blend_output_path(cfg, blender_path, source="webcam")
            )
            print(
                f"[change_face] 表情采集完成：{track.num_frames} 帧（检测到人脸 {track.num_detected} 帧），"
                f"帧率 {track.fps:.2f}"
            )
            summary = apply_expression_to_blend(
                cfg, track, blender_path, blend_out, profile=args.profile or "auto"
            )
            _print_blend_result(summary, blend_out)
    if interrupted:
        return 0
    return 0


def _pick_default_sample(cfg: ConfigNode) -> Path:
    samples_dir = Path(cfg.paths.source_samples_dir)
    if samples_dir.is_dir():
        for p in sorted(samples_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
                return p
    raise FileNotFoundError(
        f"未指定 --source，且示例目录 {samples_dir} 中没有可用图片"
    )


def cmd_web(cfg: ConfigNode, args) -> int:
    from .engine import FaceSwapEngine
    from .web import run_server
    from .webcam import CameraHub

    engine = FaceSwapEngine(cfg)
    print_providers(engine)

    camera_hub = None
    if bool(cfg.web.get("camera_enabled", False)):
        src_path = Path(args.source).expanduser() if args.source else _pick_default_sample(cfg)
        latent = engine.latent_from_file(src_path)
        print(f"[change_face] 服务端摄像头换脸，源脸：{src_path}")
        camera_hub = CameraHub(engine.create_swap_session(latent), cfg, show=bool(args.show))
        camera_hub.start()
    try:
        run_server(engine, cfg, camera_hub=camera_hub)
    except KeyboardInterrupt:
        pass
    finally:
        if camera_hub is not None:
            camera_hub.stop()
    return 0


def cmd_doctor(cfg: ConfigNode, args) -> int:
    import onnxruntime as ort

    from .engine import FaceSwapEngine
    from .runtime import prepare_dll_dirs, requested_providers, resolve_providers
    from .video import probe_video, resolve_executable

    issues: list[str] = []
    print(f"[doctor] 配置文件：{cfg._meta.config_path}")
    print(f"[doctor] 输出目录：{cfg.paths.output_dir}")
    print(f"[doctor] 示例源脸目录：{cfg.paths.source_samples_dir}")

    print("[doctor] 模型文件：")
    for label, key in (
        ("detector", "detector_model"),
        ("recognizer", "recognizer_model"),
        ("swapper", "swapper_model"),
        ("face_landmarker", "face_landmarker_model"),
    ):
        p = Path(cfg.paths[key])
        if p.is_file():
            size_mb = p.stat().st_size / (1024 * 1024)
            print(f"  - {label}: {p} ({size_mb:.1f} MB)")
        else:
            print(f"  - {label}: {p}  [缺失]")
            issues.append(f"缺少模型文件 {p}（运行 change_face download-models）")

    dll_dirs = prepare_dll_dirs(cfg)
    print("[doctor] 已注册 DLL 目录：")
    for d in dll_dirs or ["(无)"]:
        print(f"  - {d}")
    print(f"[doctor] 请求的 providers：{requested_providers(cfg)}")
    print(f"[doctor] ORT 可用 providers：{ort.get_available_providers()}")
    print(f"[doctor] 实际选择的 providers：{resolve_providers(cfg)}")

    for key in ("ffmpeg", "ffprobe"):
        found = resolve_executable(cfg, key)
        print(f"[doctor] {key}: {found or '未找到（将使用 OpenCV 回退）'}")

    from .blender import blender_status

    bs = blender_status(cfg)
    if bs["available"]:
        print(f"[doctor] Blender 运行环境：{bs['mode']} -> {bs['target']}（{bs['version']}）")
    else:
        print(f"[doctor] Blender 运行环境：不可用（{bs['error']}）")
        issues.append(f"Blender 不可用：{bs['error']}")
    char_val = (cfg.paths.get("blender_character") if isinstance(cfg.paths, dict) else None)
    if char_val:
        char = Path(char_val)
        if char.is_file():
            print(f"[doctor] 默认 Blender 角色：{char} ({char.stat().st_size / (1024 * 1024):.1f} MB)")
        else:
            print(f"[doctor] 默认 Blender 角色：{char}  [缺失]")
            issues.append(f"缺少默认 Blender 角色文件 {char}")

    if not args.no_camera:
        try:
            from .webcam import open_camera

            cap = open_camera(cfg)
            w = int(cap.get(3))
            h = int(cap.get(4))
            fps = cap.get(5)
            ok, _frame = cap.read()
            cap.release()
            if ok:
                print(f"[doctor] 摄像头 #{cfg.camera.get('index', 0)}: 可用，{w}x{h} @ {fps:.1f} FPS")
            else:
                print(f"[doctor] 摄像头 #{cfg.camera.get('index', 0)}: 已打开但读取画面失败")
                issues.append("摄像头无法读取画面")
        except Exception as exc:  # noqa: BLE001
            print(f"[doctor] 摄像头检测失败：{exc}")
            issues.append(f"摄像头不可用：{exc}")

    if not issues:
        try:
            engine = FaceSwapEngine(cfg)
            print_providers(engine)
            samples = Path(cfg.paths.source_samples_dir)
            if samples.is_dir():
                imgs = sorted(p for p in samples.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp"))
                if imgs:
                    t0 = time.time()
                    latent = engine.latent_from_file(imgs[0])
                    print(f"[doctor] 源脸特征提取冒烟测试通过：{imgs[0].name}（{(time.time() - t0) * 1000:.0f} ms）")
            if requested_providers(cfg) and "CUDAExecutionProvider" in requested_providers(cfg) and not engine.cuda_active:
                issues.append("已请求 CUDA 但未生效：请检查 CUDA 12.x / cuDNN 9 DLL 与 runtime.dll_dirs")
        except Exception as exc:  # noqa: BLE001
            print(f"[doctor] 引擎加载失败：{exc}")
            issues.append(f"引擎加载失败：{exc}")

    print("[doctor] 环境变量：")
    for key in ("CUDA_VISIBLE_DEVICES", "PYTHONIOENCODING", "OPENCV_LOG_LEVEL"):
        print(f"  - {key}={os.environ.get(key, '')}")

    if issues:
        print("[doctor] 发现问题：")
        for item in issues:
            print(f"  ! {item}")
        return 1
    print("[doctor] 全部检查通过")
    return 0


def cmd_config(cfg: ConfigNode, _args) -> int:
    print(yaml.safe_dump(snapshot(cfg), allow_unicode=True, sort_keys=False))
    return 0


def _download_file(urls: list[str], target: Path, expected_size: int = 0) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    last_err: Exception | None = None
    for url in urls:
        try:
            print(f"[download-models] 下载 {target.name} <- {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "change-face/0.1"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as f:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                last_print = 0.0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    now = time.time()
                    if now - last_print > 1.0:
                        last_print = now
                        if total > 0:
                            print(f"\r  {done / 1e6:7.1f}/{total / 1e6:.1f} MB ({100.0 * done / total:5.1f}%)", end="")
                        else:
                            print(f"\r  {done / 1e6:7.1f} MB", end="")
                print()
            actual = part.stat().st_size
            if expected_size and actual != expected_size:
                raise RuntimeError(f"文件大小不匹配：{actual} != {expected_size}")
            os.replace(part, target)
            print(f"[download-models] 完成：{target}")
            return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[download-models] 下载失败：{exc}")
    raise RuntimeError(f"无法下载 {target.name}（尝试了 {len(urls)} 个地址）：{last_err}")


def cmd_download_models(cfg: ConfigNode, _args) -> int:
    models_dir = Path(cfg.paths.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    files = cfg.models.get("files") or {}
    if not files:
        print("[download-models] 配置 models.files 为空，无需下载")
        return 0
    base_dir = Path(cfg._meta.base_dir)
    for name, spec in files.items():
        target = Path(spec.get("target") or (models_dir / name))
        if not target.is_absolute():
            target = base_dir / target
        size = int(spec.get("size") or 0)
        if target.is_file() and (size == 0 or target.stat().st_size == size):
            print(f"[download-models] 已存在且大小正确：{target}")
        else:
            _download_file(list(spec.get("urls") or []), target, size)
        unzip_to = spec.get("unzip_to")
        if unzip_to:
            dest = Path(unzip_to)
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(target) as zf:
                zf.extractall(dest)
            print(f"[download-models] 已解压到：{dest}")
    print("[download-models] 全部模型就绪")
    return 0


COMMANDS = {
    "video": cmd_video,
    "webcam": cmd_webcam,
    "web": cmd_web,
    "doctor": cmd_doctor,
    "config": cmd_config,
    "download-models": cmd_download_models,
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config, overrides=args.overrides)
        cfg = _apply_common_args(cfg, args)
        return COMMANDS[args.command](cfg, args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[change_face] 错误：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[change_face] 已中断")
        return 130

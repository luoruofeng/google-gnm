"""命令行入口：change_blender_body video / webcam / doctor / config / download-models。"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

import yaml

from .config import ConfigNode, ensure_output_dir, load_config, snapshot

_TAG = "[change_blender_body]"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="change_blender_body",
        description="GNM 全身动作/表情迁移：把视频或摄像头中的人物动作与表情生成 Blender 时间轴（GNM BODY 骨架 + 表情形态键）",
    )
    parser.add_argument(
        "--config", "-c", default=None,
        help="配置文件路径（默认读取当前目录或项目根目录的 change_blender_body.yaml，可用环境变量 CHANGE_BLENDER_BODY_CONFIG 指定）",
    )
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
        help="临时覆盖配置项，例如 --set expression.gain=1.2",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_video = sub.add_parser("video", help="从视频文件提取人物动作与表情，生成带动画的 GNM 全身 .blend 与轨道 JSON")
    p_video.add_argument("--input", "-i", required=True, help="输入视频路径")
    p_video.add_argument("--output", "-o", default=None, help="输出的带动画 .blend 路径（默认写入 outputs/ 目录）")
    p_video.add_argument("--track-output", default=None, help="动作/表情轨道 JSON 输出路径（默认写入 outputs/ 目录）")
    p_video.add_argument("--no-blend", action="store_true", help="只提取轨道 JSON，不生成 .blend")
    p_video.add_argument("--gain", type=float, default=None, help="表情强度缩放（覆盖配置 expression.gain）")
    p_video.add_argument("--shape-key-count", type=int, default=None, help="写入 Blender 的表情形态键数量上限（默认取配置 blender.shape_key_count，如 64）")
    p_video.add_argument("--start", type=float, default=None, help="起始时间（秒）")
    p_video.add_argument("--end", type=float, default=None, help="结束时间（秒）")

    p_cam = sub.add_parser("webcam", help="摄像头实时采集人物动作与表情，退出时生成带动画的 GNM 全身 .blend 与轨道 JSON")
    p_cam.add_argument("--output", "-o", default=None, help="输出的带动画 .blend 路径（默认写入 outputs/ 目录）")
    p_cam.add_argument("--track-output", default=None, help="动作/表情轨道 JSON 输出路径（默认写入 outputs/ 目录）")
    p_cam.add_argument("--no-blend", action="store_true", help="只提取轨道 JSON，不生成 .blend")
    p_cam.add_argument("--gain", type=float, default=None, help="表情强度缩放（覆盖配置 expression.gain）")
    p_cam.add_argument("--shape-key-count", type=int, default=None, help="写入 Blender 的表情形态键数量上限")
    p_cam.add_argument("--camera", type=int, default=None, help="摄像头编号（默认取配置 camera.index）")
    mode = p_cam.add_mutually_exclusive_group()
    mode.add_argument("--show", dest="show", action="store_true", default=None, help="弹出预览窗口（按 q/ESC 退出）")
    mode.add_argument("--no-show", dest="show", action="store_false", help="不弹窗（便于后台/无显示环境运行，可用 Ctrl+C 停止）")

    p_doctor = sub.add_parser("doctor", help="检查配置、模型文件、GNM 模型、Blender 运行环境与摄像头")
    p_doctor.add_argument("--no-camera", action="store_true", help="跳过摄像头检测")

    sub.add_parser("config", help="打印生效后的完整配置")
    sub.add_parser("download-models", help="按配置中的模型地址下载 MediaPipe 模型（校验文件大小）")
    return parser


def _progress_callback(label: str = "进度"):
    state = {"last_len": 0}

    def on_progress(info) -> None:
        eta = (info.total - info.frame) / info.fps if info.fps > 0 and info.total > 0 else 0.0
        text = (
            f"\r{_TAG} {label} {info.frame}/{info.total} "
            f"({info.percent:5.1f}%)  速度 {info.fps:6.1f} FPS  耗时 {info.elapsed:6.1f}s  剩余约 {eta:5.1f}s"
        )
        pad = " " * max(0, state["last_len"] - len(text))
        state["last_len"] = len(text)
        sys.stdout.write(text + pad)
        sys.stdout.flush()

    return on_progress


def _print_blend_result(summary: dict, blend_out: str | Path) -> None:
    print(
        f"{_TAG} Blender 动画完成：GNM BODY 骨架 {summary.get('joints', 0)} 关节，"
        f"动画骨骼 {summary.get('animated_bones', 0)} 根 / 动作曲线 {summary.get('motion_curves', 0)} 条，"
        f"形态键 {summary.get('expression_keys_animated', 0)}/{summary.get('expression_keys_total', 0)} 个 / "
        f"表情曲线 {summary.get('expression_curves', 0)} 条，"
        f"帧范围 {summary.get('frame_start')}~{summary.get('frame_end')} @ {float(summary.get('fps') or 0):.2f} FPS"
    )
    for w in summary.get("warnings") or []:
        print(f"{_TAG} 提示：{w}")
    print(f"{_TAG} Blender 输出：{summary.get('output') or blend_out}")


def _default_names(cfg: ConfigNode) -> tuple[str, Path]:
    out_dir = ensure_output_dir(cfg)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return stamp, out_dir


def cmd_video(cfg: ConfigNode, args) -> int:
    from .blender import apply_body_track_to_blend
    from .model import BodyModel
    from .video import extract_body_track

    in_path = Path(args.input).expanduser()
    if not in_path.is_file():
        raise FileNotFoundError(f"输入视频不存在：{in_path}")

    if args.start is not None or args.end is not None:
        print(
            f"{_TAG} 片段：{args.start if args.start is not None else 0} s ~ "
            f"{args.end if args.end is not None else '结尾'}"
        )

    stamp, out_dir = _default_names(cfg)
    track_out = (
        Path(args.track_output).expanduser()
        if args.track_output
        else out_dir / f"{in_path.stem}_{stamp}_body_track.json"
    )
    blend_out = (
        Path(args.output).expanduser()
        if args.output
        else out_dir / f"{in_path.stem}_{stamp}_body.blend"
    )

    print(f"{_TAG} 加载 GNM BODY 模型 ...")
    model = BodyModel()

    print(f"{_TAG} 动作/表情提取：{in_path}")
    t_extract = time.time()
    track = extract_body_track(
        cfg, in_path, start=args.start, end=args.end,
        progress_cb=_progress_callback("动作提取"), model=model,
    )
    print()
    if track.num_frames == 0:
        raise RuntimeError("未能从视频中读取到任何帧")
    extract_elapsed = time.time() - t_extract
    track_path = track.save_json(track_out)
    print(
        f"{_TAG} 提取完成：{track.num_frames} 帧（检测到人体 {track.num_body_detected} 帧 / 人脸 {track.num_face_detected} 帧），"
        f"帧率 {track.fps:.2f}，耗时 {extract_elapsed:.1f}s，平均 {track.num_frames / max(extract_elapsed, 1e-6):.1f} FPS"
    )
    print(f"{_TAG} 轨道输出：{track_path}")

    if args.no_blend:
        print(f"{_TAG} 已指定 --no-blend，跳过 .blend 生成")
        return 0
    print(f"{_TAG} 生成 Blender 动画：{blend_out}")
    summary = apply_body_track_to_blend(
        cfg, track, blend_out, model=model, gain=args.gain, shape_key_count=args.shape_key_count
    )
    _print_blend_result(summary, blend_out)
    return 0


def cmd_webcam(cfg: ConfigNode, args) -> int:
    from .blender import apply_body_track_to_blend
    from .model import BodyModel
    from .webcam import WebcamCollector, run_webcam

    if args.camera is not None:
        cfg.camera["index"] = int(args.camera)

    stamp, out_dir = _default_names(cfg)
    track_out = Path(args.track_output).expanduser() if args.track_output else out_dir / f"webcam_{stamp}_body_track.json"
    blend_out = Path(args.output).expanduser() if args.output else out_dir / f"webcam_{stamp}_body.blend"

    print(f"{_TAG} 加载 GNM BODY 模型 ...")
    model = BodyModel()
    collector = WebcamCollector(cfg, model, gain=args.gain)
    for w in collector.extractor.warnings:
        print(f"{_TAG} 提示：{w}")

    print(f"{_TAG} 摄像头采集中（预览窗口按 q/ESC 退出；无窗口时按 Ctrl+C 退出）...")
    try:
        stats = run_webcam(cfg, collector, show=args.show)
    except KeyboardInterrupt:
        print()
        print(f"{_TAG} 收到中断，结束采集")
        stats = {"frames": len(collector.timestamps), "elapsed": 0.0, "fps": 0.0}
    track = collector.finish()
    print()
    if track.num_frames == 0:
        raise RuntimeError("摄像头未采集到任何帧")
    track_path = track.save_json(track_out)
    print(
        f"{_TAG} 采集完成：{track.num_frames} 帧（检测到人体 {track.num_body_detected} 帧 / 人脸 {track.num_face_detected} 帧），"
        f"帧率 {track.fps:.2f}，耗时 {stats.get('elapsed', 0.0):.1f}s"
    )
    print(f"{_TAG} 轨道输出：{track_path}")

    if args.no_blend:
        print(f"{_TAG} 已指定 --no-blend，跳过 .blend 生成")
        return 0

    print(f"{_TAG} 生成 Blender 动画：{blend_out}")
    summary = apply_body_track_to_blend(
        cfg, track, blend_out, model=model, gain=args.gain, shape_key_count=args.shape_key_count
    )
    _print_blend_result(summary, blend_out)
    return 0


def cmd_doctor(cfg: ConfigNode, args) -> int:
    from .blender import blender_status
    from .video import resolve_executable

    ok = True

    def report(flag: bool, label: str, detail: str = "") -> None:
        nonlocal ok
        if not flag:
            ok = False
        mark = "OK " if flag else "FAIL"
        print(f"{_TAG} [{mark}] {label}{('：' + detail) if detail else ''}")

    paths = cfg.paths
    print(f"{_TAG} 配置：{(cfg.get('_meta') or {}).get('config_path')}")
    for label, key in (("Pose 模型", "pose_landmarker_model"), ("人脸模型", "face_landmarker_model")):
        p = Path(paths.get(key) or "")
        exists = p.is_file()
        size = p.stat().st_size if exists else 0
        report(exists, label, f"{p}（{size} 字节）" if exists else f"{p} 不存在，请运行 change_blender_body download-models")
    out_dir = Path(paths.output_dir)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        report(True, "输出目录", str(out_dir))
    except Exception as exc:  # noqa: BLE001
        report(False, "输出目录", f"{out_dir} 无法创建：{exc}")

    ffmpeg = resolve_executable(cfg, "ffmpeg")
    report(bool(ffmpeg), "FFmpeg", ffmpeg or "未找到（将回退 OpenCV 逐帧读取）")
    ffprobe = resolve_executable(cfg, "ffprobe")
    report(bool(ffprobe), "FFprobe", ffprobe or "未找到（可选，仅用于探测音轨）")

    try:
        import numpy as np

        from .model import BodyModel

        t0 = time.time()
        model = BodyModel()
        smoke = model.openxr_to_pca(np.zeros(model.openxr_dim, dtype=np.float32))
        report(
            smoke.shape[-1] == model.expression_dim,
            "GNM BODY 模型",
            f"关节 {model.num_joints}，顶点 {model.template_vertices.shape[0]}，表情 PCA {model.expression_dim}，"
            f"加载耗时 {time.time() - t0:.1f}s",
        )
    except Exception as exc:  # noqa: BLE001
        report(False, "GNM BODY 模型", f"{type(exc).__name__}: {exc}")

    status = blender_status(cfg)
    report(
        bool(status.get("available")),
        "Blender 运行环境",
        f"{status.get('mode')} {status.get('target')}（{status.get('version') or status.get('error')}）",
    )

    if not getattr(args, "no_camera", False):
        try:
            from .webcam import open_camera

            cap = open_camera(cfg)
            w = int(cap.get(3) or 0)
            h = int(cap.get(4) or 0)
            cap.release()
            report(True, "摄像头", f"已打开（{w}x{h}）")
        except Exception as exc:  # noqa: BLE001
            print(f"{_TAG} [WARN] 摄像头：{exc}")

    print(f"{_TAG} 检查结果：{'全部通过' if ok else '存在缺失项，请根据上面提示修复'}")
    return 0 if ok else 1


def cmd_config(cfg: ConfigNode, args) -> int:
    print(yaml.safe_dump(snapshot(cfg), allow_unicode=True, sort_keys=False))
    return 0


def _download_file(url: str, dest_part: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 change-blender-body/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest_part, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def _download_file_curl(url: str, dest_part: Path) -> bool:
    import shutil
    import subprocess

    curl = shutil.which("curl") or shutil.which("curl.exe")
    if not curl:
        return False
    proc = subprocess.run(
        [curl, "-L", "--fail", "--retry", "2", "-o", str(dest_part), url],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    return proc.returncode == 0 and dest_part.is_file()


def cmd_download_models(cfg: ConfigNode, args) -> int:
    specs = (cfg.get("models") or {}).get("files") or {}
    if not specs:
        print(f"{_TAG} 配置中没有 models.files，无需下载")
        return 0
    failed = 0
    for name, spec in specs.items():
        if not isinstance(spec, dict):
            continue
        target = Path(spec.get("target") or name)
        expected = int(spec.get("size", 0) or 0)
        urls = [str(u) for u in (spec.get("urls") or [])]
        if not urls:
            print(f"{_TAG} 跳过 {name}：未配置 urls")
            continue
        if target.is_file() and (expected <= 0 or target.stat().st_size == expected):
            print(f"{_TAG} 已存在：{target}（{target.stat().st_size} 字节）")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        done = False
        errors: list[str] = []
        for url in urls:
            if part.exists():
                try:
                    part.unlink()
                except Exception:
                    pass
            print(f"{_TAG} 下载 {name} ← {url}")
            try:
                try:
                    _download_file(url, part)
                except Exception as exc:  # noqa: BLE001
                    if not _download_file_curl(url, part):
                        raise RuntimeError(f"urllib 失败：{exc}；curl 回退也失败") from exc
                size = part.stat().st_size if part.is_file() else 0
                if expected > 0 and size != expected:
                    raise RuntimeError(f"文件大小不符：期望 {expected} 字节，实际 {size} 字节")
                if part.is_file() and size > 0:
                    if target.exists():
                        target.unlink()
                    part.replace(target)
                    print(f"{_TAG} 完成：{target}（{size} 字节）")
                    done = True
                    break
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{url} → {exc}")
                print(f"{_TAG} 下载失败：{exc}")
        if not done:
            failed += 1
            print(f"{_TAG} {name} 全部地址均失败：")
            for e in errors:
                print(f"{_TAG}   - {e}")
    return 1 if failed else 0


def _apply_common_args(cfg: ConfigNode, args) -> ConfigNode:
    if getattr(args, "gain", None) is not None:
        cfg.expression["gain"] = float(args.gain)
    if getattr(args, "shape_key_count", None) is not None:
        cfg.blender["shape_key_count"] = max(0, int(args.shape_key_count))
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config, args.overrides)
        cfg = _apply_common_args(cfg, args)
        if args.command == "video":
            return cmd_video(cfg, args)
        if args.command == "webcam":
            return cmd_webcam(cfg, args)
        if args.command == "doctor":
            return cmd_doctor(cfg, args)
        if args.command == "config":
            return cmd_config(cfg, args)
        if args.command == "download-models":
            return cmd_download_models(cfg, args)
        parser.error(f"未知命令：{args.command}")
        return 2
    except KeyboardInterrupt:
        print(f"\n{_TAG} 已取消")
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"{_TAG} 错误：{exc}", file=sys.stderr)
        return 1

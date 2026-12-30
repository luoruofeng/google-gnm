"""Blender 集成：把 GNM 全身动作 + 表情轨道写成原生 GNM BODY 的带动画 .blend。

运行方式二选一：
  1) 当前 Python 安装了 bpy 模块（pip install bpy）→ 直接用当前解释器跑 blender_apply.py
  2) 配置 paths.blender 或系统 PATH 中有 blender 可执行文件 → 用 blender --background --python 跑
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .config import ConfigNode, ensure_output_dir

_SCRIPT = Path(__file__).resolve().parent / "blender_apply.py"


def _blender_config_value(cfg: ConfigNode) -> str:
    paths = cfg.get("paths") or {}
    return str(paths.get("blender") or "").strip()


def resolve_blender(cfg: ConfigNode) -> tuple[str, str]:
    """返回 (mode, target)：mode 为 'bpy' 时 target 是解释器路径；'exe' 时 target 是 blender 可执行文件。"""
    configured = _blender_config_value(cfg)
    if configured:
        found = shutil.which(configured)
        if found:
            return "exe", found
        p = Path(configured)
        if p.is_file():
            return "exe", str(p)
        raise RuntimeError(f"配置 paths.blender={configured} 不存在或不可执行；可改为留空以自动探测")

    try:
        if importlib.util.find_spec("bpy") is not None:
            return "bpy", sys.executable
    except Exception:
        pass
    found = shutil.which("blender")
    if found:
        return "exe", found
    raise RuntimeError(
        "未找到 Blender 运行环境：请执行 `pip install bpy`（使用内置 bpy 模块），"
        "或安装 Blender 并在配置 paths.blender 指定 blender 可执行文件"
    )


def blender_status(cfg: ConfigNode) -> dict:
    """供 doctor 使用的环境探测，不抛异常。"""
    try:
        mode, target = resolve_blender(cfg)
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "mode": None, "target": None, "error": str(exc)}
    info = {"available": True, "mode": mode, "target": target, "error": None, "version": None}
    try:
        if mode == "bpy":
            import bpy  # 仅在 doctor 冒烟时导入

            info["version"] = bpy.app.version_string
        else:
            out = subprocess.run(
                [target, "--version"], capture_output=True, text=True, timeout=30,
                encoding="utf-8", errors="replace",
            )
            info["version"] = (out.stdout.splitlines() or [""])[0].strip()
    except Exception as exc:  # noqa: BLE001
        info["version"] = f"(无法读取版本：{exc})"
    return info


def default_blend_output_path(cfg: ConfigNode, source: str | Path, tag: str = "body") -> Path:
    out_dir = ensure_output_dir(cfg)
    stem = Path(source).stem
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return out_dir / f"{stem}_{stamp}_{tag}.blend"


def apply_body_track_to_blend(
    cfg: ConfigNode,
    track,
    output_blend: str | Path,
    model=None,
    gain: float | None = None,
    shape_key_count: int | None = None,
    timeout: float | None = None,
) -> dict:
    """把全身动作 + 表情轨道写入 GNM 原生 .blend，返回 blender_apply.py 的摘要。"""
    from .track import BodyMotionTrack

    output_blend = Path(output_blend).expanduser()
    if not output_blend.is_absolute():
        output_blend = (Path.cwd() / output_blend).resolve()
    output_blend.parent.mkdir(parents=True, exist_ok=True)

    bcfg = cfg.get("blender") or {}
    if gain is None:
        g_val = bcfg.get("gain", 1.0)
        gain = float(1.0 if g_val is None else g_val)
    if shape_key_count is None:
        k_val = bcfg.get("shape_key_count", 64)
        shape_key_count = int(64 if k_val is None else k_val)
    shape_key_count = max(0, int(shape_key_count))

    if isinstance(track, BodyMotionTrack):
        if track.num_frames == 0:
            raise ValueError("动作轨道为空（没有可用帧）")
    tmpdir = Path(tempfile.mkdtemp(prefix="change_blender_body_"))
    try:
        if model is None:
            from .model import BodyModel

            model = BodyModel()
        if isinstance(track, (str, os.PathLike)):
            track_json = Path(track).expanduser().resolve()
            if not track_json.is_file():
                raise FileNotFoundError(f"找不到动作轨道文件：{track_json}")
            data = json.loads(track_json.read_text(encoding="utf-8"))
            coefficients = _frames_to_array(data.get("frames") or [], "expression", len(data.get("expression_names") or []))
        else:
            track_json = track.save_json(tmpdir / "body_track.json")
            coefficients = track.expressions_array()

        expr_indices = model.select_expression_indices(coefficients, shape_key_count)
        data_npz = model.export_blend_data(tmpdir / "gnm_body_data.npz", expr_indices)

        mode, target = resolve_blender(cfg)
        summary_path = tmpdir / "summary.json"
        script_args = [
            "--track", str(track_json),
            "--data", str(data_npz),
            "--output", str(output_blend),
            "--summary", str(summary_path),
            "--gain", f"{float(gain):.4f}",
        ]
        if mode == "bpy":
            cmd = [target, str(_SCRIPT), "--"] + script_args
        else:
            cmd = [target, "--background", "--disable-autoexec", "--python", str(_SCRIPT), "--"] + script_args

        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        timeout_s = float(timeout or bcfg.get("timeout_seconds", 900) or 900)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                env=env,
                cwd=str(tmpdir),
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Blender 处理超时（{timeout_s:.0f}s）：{exc}") from exc

        summary: dict = {}
        if summary_path.is_file():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                summary = {}
        if proc.returncode != 0 or not summary.get("ok"):
            detail = summary.get("error") or ""
            if summary.get("traceback"):
                detail = f"{detail}\n{summary['traceback']}"
            tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-15:])
            raise RuntimeError(
                f"Blender 写入全身动画失败：{detail or tail or f'退出码 {proc.returncode}'}"
            )
        if not output_blend.is_file():
            raise RuntimeError(f"Blender 未生成输出文件：{output_blend}")
        summary["output"] = str(output_blend)
        summary["mode"] = mode
        summary["gain"] = float(gain)
        summary["selected_expression_indices"] = [int(i) for i in expr_indices]
        return summary
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _frames_to_array(frames: list[dict], key: str, dim: int) -> "object":
    import numpy as np

    if not frames:
        return np.zeros((0, dim), dtype=np.float32)
    return np.asarray([fr[key] for fr in frames], dtype=np.float32)

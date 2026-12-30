"""Blender 集成：把表情轨道应用到 .blend 人物文件并另存为带动画的新 .blend。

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

    # 自动：优先 bpy 模块，其次 PATH 中的 blender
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
                [target, "--version"], capture_output=True, text=True, timeout=30, encoding="utf-8", errors="replace"
            )
            info["version"] = (out.stdout.splitlines() or [""])[0].strip()
    except Exception as exc:  # noqa: BLE001
        info["version"] = f"(无法读取版本：{exc})"
    return info


def default_blend_output_path(cfg: ConfigNode, input_blend: str | Path, source: str | Path | None = None) -> Path:
    out_dir = ensure_output_dir(cfg)
    stem = Path(input_blend).stem
    stamp = time.strftime("%Y%m%d_%H%M%S")
    suffix = f"_{Path(source).stem}" if source else ""
    return out_dir / f"{stem}{suffix}_{stamp}_expression.blend"


def apply_expression_to_blend(
    cfg: ConfigNode,
    track,
    input_blend: str | Path,
    output_blend: str | Path,
    profile: str = "auto",
    gain: float | None = None,
    mapping: dict | None = None,
    timeout: float | None = None,
) -> dict:
    """把表情轨道写入 .blend 人物并另存，返回 blender_apply.py 的摘要（含 output/profile/frames 等）。"""
    input_blend = Path(input_blend).expanduser().resolve()
    if not input_blend.is_file():
        raise FileNotFoundError(f"找不到 Blender 人物文件：{input_blend}")
    output_blend = Path(output_blend).expanduser()
    if not output_blend.is_absolute():
        output_blend = (Path.cwd() / output_blend).resolve()
    if output_blend == input_blend:
        raise ValueError("输出 .blend 不能覆盖输入 .blend，请指定不同的输出路径")
    output_blend.parent.mkdir(parents=True, exist_ok=True)

    if gain is None:
        ecfg = cfg.get("expression") or {}
        gain = float(ecfg.get("blender_gain", 1.0) if ecfg.get("blender_gain", 1.0) is not None else 1.0)
    if profile in (None, "", "auto"):
        profile = str((cfg.get("expression") or {}).get("profile", "auto") or "auto")
    else:
        profile = str(profile)
    if not mapping:
        mcfg = (cfg.get("expression") or {}).get("mapping")
        if isinstance(mcfg, dict) and mcfg:
            mapping = mcfg

    mode, target = resolve_blender(cfg)

    tmpdir = Path(tempfile.mkdtemp(prefix="change_face_blend_"))
    try:
        if isinstance(track, (str, os.PathLike)):
            track_json = Path(track).expanduser().resolve()
            if not track_json.is_file():
                raise FileNotFoundError(f"找不到表情轨道文件：{track_json}")
        else:
            track_json = track.save_json(tmpdir / "expression_track.json")
        summary_path = tmpdir / "summary.json"
        mapping_arg = ""
        if mapping:
            mapping_path = tmpdir / "mapping.json"
            with open(mapping_path, "w", encoding="utf-8") as f:
                json.dump(mapping, f, ensure_ascii=False)
            mapping_arg = str(mapping_path)

        script_args = [
            "--track", str(track_json),
            "--input", str(input_blend),
            "--output", str(output_blend),
            "--summary", str(summary_path),
            "--profile", profile,
            "--gain", f"{float(gain):.4f}",
            "--mapping", mapping_arg,
        ]
        if mode == "bpy":
            cmd = [target, str(_SCRIPT), "--"] + script_args
        else:
            cmd = [target, "--background", "--disable-autoexec", "--python", str(_SCRIPT), "--"] + script_args

        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=float(timeout or 900.0),
                env=env,
                cwd=str(tmpdir),
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Blender 处理超时（{timeout or 900}s）：{exc}") from exc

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
                f"Blender 写入表情动画失败：{detail or tail or f'退出码 {proc.returncode}'}"
            )
        if not output_blend.is_file():
            raise RuntimeError(f"Blender 未生成输出文件：{output_blend}")
        summary["output"] = str(output_blend)
        summary["mode"] = mode
        return summary
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

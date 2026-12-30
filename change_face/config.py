"""配置加载：YAML + 环境变量展开 + 路径解析。"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

CONFIG_ENV_VAR = "CHANGE_FACE_CONFIG"
DEFAULT_CONFIG_NAME = "change_face.yaml"

_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigNode(dict):
    """支持属性访问的嵌套 dict。"""

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _to_node(value: Any) -> Any:
    if isinstance(value, dict):
        return ConfigNode({k: _to_node(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_to_node(v) for v in value]
    return value


def _expand_placeholders(value: Any) -> Any:
    if isinstance(value, str):
        def repl(match: re.Match) -> str:
            name, default = match.group(1), match.group(2)
            env_val = os.environ.get(name)
            if env_val is not None and env_val != "":
                return env_val
            return default if default is not None else ""

        return _PLACEHOLDER.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand_placeholders(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_placeholders(v) for v in value]
    return value


def _apply_env_section(raw: dict) -> None:
    for key, value in (raw.get("env") or {}).items():
        val = _expand_placeholders(str(value))
        os.environ.setdefault(str(key), val)


def _resolve_path(base: Path, value: Any) -> Any:
    if not isinstance(value, str) or not value:
        return value
    p = Path(value)
    if p.is_absolute():
        return str(p)
    return str((base / p).resolve())


def _resolve_paths(cfg: ConfigNode, base: Path) -> None:
    paths = cfg.get("paths") or {}
    for key in (
        "models_dir", "detector_model", "recognizer_model", "swapper_model", "output_dir", "source_samples_dir",
        "face_landmarker_model", "blender_character",
    ):
        if key in paths:
            paths[key] = _resolve_path(base, paths[key])
    # 可执行程序：裸命令名（如 ffmpeg）保持原样，带路径分隔符的解析为绝对路径
    for key in ("ffmpeg", "ffprobe", "blender"):
        val = paths.get(key)
        if isinstance(val, str) and ("/" in val or "\\" in val):
            paths[key] = _resolve_path(base, val)
    # 运行时 DLL 目录
    rt = cfg.get("runtime") or {}
    rt["dll_dirs"] = [_resolve_path(base, d) for d in (rt.get("dll_dirs") or [])]
    # 模型下载/解压目标
    for spec in ((cfg.get("models") or {}).get("files") or {}).values():
        if isinstance(spec, dict) and spec.get("unzip_to"):
            spec["unzip_to"] = _resolve_path(base, spec["unzip_to"])


def find_config_path(path: str | os.PathLike | None = None) -> Path:
    if path:
        return Path(path).expanduser().resolve()
    env_path = os.environ.get(CONFIG_ENV_VAR)
    if env_path:
        return Path(env_path).expanduser().resolve()
    candidate = Path.cwd() / DEFAULT_CONFIG_NAME
    if candidate.is_file():
        return candidate.resolve()
    base_dir = Path(__file__).resolve().parent.parent
    candidate = base_dir / DEFAULT_CONFIG_NAME
    if candidate.is_file():
        return candidate.resolve()
    raise FileNotFoundError(
        f"找不到配置文件 {DEFAULT_CONFIG_NAME}，请用 --config 指定或设置 {CONFIG_ENV_VAR}"
    )


def load_config(path: str | os.PathLike | None = None, overrides: list[str] | None = None) -> ConfigNode:
    cfg_path = find_config_path(path)
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"配置文件格式错误：{cfg_path}")
    _apply_env_section(raw)
    raw = _expand_placeholders(raw)
    cfg = _to_node(raw)
    cfg.setdefault("env", ConfigNode())
    cfg.setdefault("paths", ConfigNode())
    cfg.setdefault("models", ConfigNode())
    cfg.setdefault("runtime", ConfigNode())
    cfg.setdefault("detector", ConfigNode())
    cfg.setdefault("swap", ConfigNode())
    cfg.setdefault("video", ConfigNode())
    cfg.setdefault("camera", ConfigNode())
    cfg.setdefault("web", ConfigNode())
    cfg.setdefault("expression", ConfigNode())
    _resolve_paths(cfg, cfg_path.parent)
    for item in overrides or []:
        apply_override(cfg, item)
    cfg["_meta"] = ConfigNode(config_path=str(cfg_path), base_dir=str(cfg_path.parent))
    return cfg


def apply_override(cfg: ConfigNode, item: str) -> None:
    """应用形如 `web.port=8000` 的覆盖项（值按 YAML 语法解析）。"""
    if "=" not in item:
        raise ValueError(f"--set 参数格式应为 key=value，收到：{item}")
    key, raw_val = item.split("=", 1)
    parts = [p for p in key.strip().split(".") if p]
    if not parts:
        raise ValueError(f"无效的覆盖项：{item}")
    node: Any = cfg
    for p in parts[:-1]:
        if p not in node or not isinstance(node[p], dict):
            node[p] = ConfigNode()
        node = node[p]
    node[parts[-1]] = yaml.safe_load(raw_val)


def snapshot(cfg: ConfigNode) -> dict:
    """返回可打印的纯 dict 视图（去掉内部字段）。"""
    out = {}
    for k, v in cfg.items():
        if k.startswith("_"):
            continue
        out[k] = copy.deepcopy(_plain(v))
    return out


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def ensure_output_dir(cfg: ConfigNode, *sub: str) -> Path:
    out = Path(cfg.paths.output_dir)
    if sub:
        out = out.joinpath(*sub)
    out.mkdir(parents=True, exist_ok=True)
    return out

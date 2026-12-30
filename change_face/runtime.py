"""ONNX Runtime 运行环境：DLL 目录注册、执行提供程序选择、Session 创建。"""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import onnxruntime as ort

_DLL_HANDLES: list = []
_REGISTERED_DIRS: list[str] = []

_PROVIDER_ALIASES = {
    "cuda": "CUDAExecutionProvider",
    "gpu": "CUDAExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
    "dml": "DmlExecutionProvider",
    "directml": "DmlExecutionProvider",
    "cpu": "CPUExecutionProvider",
}

_GRAPH_OPT = {
    "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}


def _register_dir(directory: str) -> bool:
    if not os.path.isdir(directory):
        return False
    key = os.path.normcase(os.path.abspath(directory))
    if key in {os.path.normcase(d) for d in _REGISTERED_DIRS}:
        return False
    _REGISTERED_DIRS.append(directory)
    try:
        _DLL_HANDLES.append(os.add_dll_directory(directory))
    except OSError:
        pass
    os.environ["PATH"] = directory + os.pathsep + os.environ.get("PATH", "")
    return True


def discover_dll_dirs(cfg) -> list[str]:
    """按优先级收集 CUDA / cuDNN 的 DLL 目录。"""
    rt = cfg.runtime
    dirs: list[str] = []
    for d in rt.get("dll_dirs") or []:
        dirs.append(str(d))

    if rt.get("auto_detect_dlls", True):
        for env_name in ("CUDNN_PATH", "CUDNN_HOME", "CUDA_PATH", "CUDA_HOME"):
            val = os.environ.get(env_name)
            if val:
                dirs.extend([val, os.path.join(val, "bin")])
        dirs.extend(sorted(glob.glob("C:/Program Files/NVIDIA/CUDNN/v*/bin"), reverse=True))
        dirs.extend(sorted(glob.glob("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v*/bin"), reverse=True))
        nvidia_pkg_dir = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
        if nvidia_pkg_dir.is_dir():
            for sub in sorted(nvidia_pkg_dir.iterdir()):
                bin_dir = sub / "bin"
                if bin_dir.is_dir():
                    dirs.append(str(bin_dir))
        # 若通过 conda 等安装，尝试从 CUDA_PATH 所在目录补充
    seen: set[str] = set()
    result: list[str] = []
    for d in dirs:
        norm = os.path.normcase(os.path.abspath(d))
        if norm not in seen and os.path.isdir(d):
            seen.add(norm)
            result.append(os.path.abspath(d))
    return result


def prepare_dll_dirs(cfg) -> list[str]:
    """注册 DLL 目录（幂等），返回已注册目录列表。"""
    for d in discover_dll_dirs(cfg):
        _register_dir(d)
    return list(_REGISTERED_DIRS)


def requested_providers(cfg) -> list[str]:
    wanted = cfg.runtime.get("providers") or ["cuda", "cpu"]
    if isinstance(wanted, str):
        wanted = [wanted]
    out: list[str] = []
    for name in wanted:
        ep = _PROVIDER_ALIASES.get(str(name).strip().lower())
        if ep and ep not in out:
            out.append(ep)
    return out


def resolve_providers(cfg) -> list[tuple[str, dict]]:
    available = set(ort.get_available_providers())
    chosen: list[tuple[str, dict]] = []
    for ep in requested_providers(cfg):
        if ep not in available:
            continue
        options: dict = {}
        if ep == "CUDAExecutionProvider":
            options = {"device_id": int(cfg.runtime.get("device_id", 0))}
            algo = cfg.runtime.get("cudnn_conv_algo_search")
            if algo:
                options["cudnn_conv_algo_search"] = str(algo).strip().upper()
        chosen.append((ep, options))
    if not chosen:
        chosen = [("CPUExecutionProvider", {})]
    return chosen


def create_session(cfg, model_path: str | os.PathLike, label: str = "model") -> ort.InferenceSession:
    """按配置创建 ONNX Runtime Session，并校验 CUDA 是否真正生效。"""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"模型文件不存在：{path}（可运行 `change_face download-models` 下载，或在配置 paths 中修改路径）"
        )
    prepare_dll_dirs(cfg)
    providers = resolve_providers(cfg)

    so = ort.SessionOptions()
    opt_level = str(cfg.runtime.get("graph_optimization", "all")).lower()
    so.graph_optimization_level = _GRAPH_OPT.get(opt_level, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
    threads = int(cfg.runtime.get("intra_op_threads", 0) or 0)
    if threads > 0:
        so.intra_op_num_threads = threads
    so.log_severity_level = int(cfg.runtime.get("log_severity", 3))

    try:
        session = ort.InferenceSession(
            str(path),
            sess_options=so,
            providers=[ep for ep, _ in providers],
            provider_options=[opts for _, opts in providers],
        )
    except Exception as exc:
        wanted = requested_providers(cfg)
        if "CUDAExecutionProvider" in wanted and cfg.runtime.get("cuda_required", False):
            raise RuntimeError(
                f"[{label}] CUDA 初始化失败：{exc}\n"
                "请检查配置 runtime.dll_dirs 是否指向 CUDA 12.x / cuDNN 9 的 bin 目录"
            ) from exc
        # 回退到 CPU
        session = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])

    active = session.get_providers()
    wanted = requested_providers(cfg)
    if "CUDAExecutionProvider" in wanted and "CUDAExecutionProvider" not in active:
        msg = (
            f"[{label}] 已请求 CUDA 但实际运行在 {active}。"
            "请确认 CUDA 12.x 与 cuDNN 9 的 DLL 目录已加入配置 runtime.dll_dirs。"
        )
        if cfg.runtime.get("cuda_required", False):
            raise RuntimeError(msg)
        print(f"[change_face] 警告：{msg}")
    return session

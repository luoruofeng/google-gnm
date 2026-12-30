"""Blender 端脚本：把表情轨道写成形态键/面部骨骼关键帧并保存 .blend。

可被两种方式执行：
  1) 当前 Python 已安装 bpy 模块：python blender_apply.py -- --track ... --input ... --output ...
  2) 外部 Blender：blender --background --python blender_apply.py -- --track ... --input ... --output ...

脚本自带全部依赖（仅 bpy + 标准库），不导入 change_face 包。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from pathlib import Path

import bpy

INTERP_LINEAR = 1


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[1:]
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    p = argparse.ArgumentParser()
    p.add_argument("--track", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--profile", default="auto")
    p.add_argument("--gain", type=float, default=1.0)
    p.add_argument("--mapping", default="")
    return p.parse_args(argv)


def _canon(name: str) -> str:
    s = re.sub(r"[^a-z0-9]", "", str(name).lower())
    if s.endswith("left"):
        s = s[:-4] + "l"
    elif s.endswith("right"):
        s = s[:-5] + "r"
    return s


_ALIASES = {
    "blinkl": "eyeblinkl",
    "blinkr": "eyeblinkr",
    "smilel": "mouthsmilel",
    "smiler": "mouthsmiler",
    "frownl": "mouthfrownl",
    "frownr": "mouthfrownr",
    "mouthopen": "jawopen",
    "openmouth": "jawopen",
    "pucker": "mouthpucker",
    "eyeblinkleft": "eyeblinkl",
    "eyeblinkright": "eyeblinkr",
}


def _arkit_table(names: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """返回 (canon(arkit)->arkit原名, canon(别名)->arkit原名)。"""
    by_canon: dict[str, str] = {}
    for n in names:
        by_canon[_canon(n)] = n
    alias_to_arkit: dict[str, str] = {}
    for alias, target in _ALIASES.items():
        if target in by_canon:
            alias_to_arkit[_canon(alias)] = by_canon[target]
    return by_canon, alias_to_arkit


def _create_action(id_block, name: str, id_type: str | None = None) -> bpy.types.Action:
    """在 Blender 4.4+/5.x 的分层 Action API 下创建并绑定动作。"""
    ad = id_block.animation_data or id_block.animation_data_create()
    # 同名 action 已存在（极少见）时复用一个新名字，避免覆盖其他目标
    action_name = name
    idx = 1
    while action_name in bpy.data.actions:
        idx += 1
        action_name = f"{name}_{idx}"
    action = bpy.data.actions.new(action_name)
    action.use_fake_user = True
    ad.action = action
    if hasattr(action, "slots") and hasattr(ad, "action_slot"):
        try:
            if len(action.slots) == 0:
                idt = id_type or str(getattr(id_block, "id_type", "OBJECT") or "OBJECT")
                if idt not in {"OBJECT", "KEY", "ARMATURE", "MESH", "CAMERA", "LIGHT"}:
                    idt = "OBJECT"
                slot = action.slots.new(id_type=idt, name=id_block.name)
                ad.action_slot = slot
        except Exception:
            pass
    return action


def _write_curves(action, id_block, curves: dict[tuple[str, int], list[float]], frames: int) -> int:
    """把 {通道: 每帧值} 批量写入 F-Curve，返回写入的曲线数。"""
    written = 0
    for (data_path, index), values in curves.items():
        if not values:
            continue
        if max(abs(v) for v in values) < 1e-5:
            continue
        group_name = ""
        m = re.search(r'"([^"]+)"', data_path)
        if m:
            group_name = m.group(1)
        if hasattr(action, "fcurve_ensure_for_datablock"):
            fc = action.fcurve_ensure_for_datablock(id_block, data_path, index=index, group_name=group_name)
        else:
            # 旧版 Blender 回退：先插入一帧让关键帧曲线自动创建
            raise RuntimeError("需要 Blender 4.4+ / bpy 5.x（分层 Action API 不可用）")
        n = len(values)
        fc.keyframe_points.add(n)
        kps = fc.keyframe_points
        co: list[float] = []
        for i, v in enumerate(values):
            co.extend((float(i + 1), float(v)))
        kps.foreach_set("co", co)
        kps.foreach_set("interpolation", [INTERP_LINEAR] * n)
        try:
            kps.foreach_set("handle_left_type", [0] * n)
            kps.foreach_set("handle_right_type", [0] * n)
        except Exception:
            pass
        fc.update()
        written += 1
    return written


# ---------------------------------------------------------------------------
# Rain v3 (Blender Studio, CloudRig) 面部控制器配置
# 通道为骨骼局部空间：location 0/1/2 = X/Y/Z，rotation_euler 0/1/2 = X/Y/Z
# 轴向与正负号已通过对 Rain v3.2 逐姿势渲染校准
# ---------------------------------------------------------------------------

_RAIN_SIGNATURE = ("MSTR-Jaw", "ACT-Lips_Corner.L", "ACT-Eyelid_Upper.L", "MSTR-Eyebrow.L", "MSTR-Mouth")

_RAIN_CLAMP: dict[str, dict[str, tuple[float, float]]] = {
    "MSTR-Jaw": {"rx": (0.0, 0.48), "rz": (-0.16, 0.16), "ly": (-0.005, 0.018)},
    "MSTR-Mouth": {"lx": (-0.022, 0.022), "ly": (-0.028, 0.028), "lz": (-0.028, 0.03)},
    "MSTR-UpperLip": {"ly": (-0.02, 0.022)},
    "MSTR-LowerLip": {"ly": (-0.022, 0.02)},
    "ACT-Lips_Corner.L": {"ly": (-0.026, 0.034), "lz": (-0.02, 0.055)},
    "ACT-Lips_Corner.R": {"ly": (-0.026, 0.034), "lz": (-0.02, 0.055)},
    "MSTR-Eyebrow.L": {"ly": (-0.032, 0.032)},
    "MSTR-Eyebrow.R": {"ly": (-0.032, 0.032)},
    "ACT-Eyelid_Upper.L": {"rx": (-0.68, 0.6), "ly": (-0.015, 0.02)},
    "ACT-Eyelid_Upper.R": {"rx": (-0.68, 0.6), "ly": (-0.015, 0.02)},
    "ACT-Eyelid_Lower.L": {"rx": (-0.5, 0.52), "ly": (-0.018, 0.012)},
    "ACT-Eyelid_Lower.R": {"rx": (-0.5, 0.52), "ly": (-0.018, 0.012)},
    "MSTR-Eye.L": {"rx": (-0.32, 0.32), "rz": (-0.32, 0.32)},
    "MSTR-Eye.R": {"rx": (-0.32, 0.32), "rz": (-0.32, 0.32)},
    "SK-Cheek_Puff.L": {"ly": (0.0, 0.022)},
    "SK-Cheek_Puff.R": {"ly": (0.0, 0.022)},
    "ACT-Sneer.L": {"ly": (-0.005, 0.022)},
    "ACT-Sneer.R": {"ly": (-0.005, 0.022)},
    "ACT-Cheek_Outer.L": {"ly": (-0.02, 0.045)},
    "ACT-Cheek_Outer.R": {"ly": (-0.02, 0.045)},
    "ACT-Lip_Roll_Upper": {"rx": (-1.05, 1.05)},
    "ACT-Lip_Roll_Lower": {"rx": (-1.05, 1.05)},
    "CTR-Nose_Bottom": {"rx": (-0.2, 0.2), "ly": (-0.005, 0.018)},
    "SK-Lip_Puff_Upper": {"ly": (0.0, 0.012)},
    "SK-Lip_Puff_Lower": {"ly": (0.0, 0.012)},
}


def _rain_values(w: dict[str, float]) -> dict[tuple[str, str, int], float]:
    """把 52 个 ARKit blendshape 线性映射为 Rain 面部控制器通道值。"""
    g = lambda n: float(w.get(n, 0.0))
    out: dict[tuple[str, str, int], float] = {}

    def add(bone: str, prop: str, idx: int, val: float) -> None:
        key = (bone, prop, idx)
        out[key] = out.get(key, 0.0) + val

    # 下颌
    add("MSTR-Jaw", "rotation_euler", 0, 0.42 * g("jawOpen"))
    add("MSTR-Jaw", "rotation_euler", 2, 0.12 * (g("jawRight") - g("jawLeft")))
    add("MSTR-Jaw", "location", 1, 0.012 * g("jawForward"))

    puck = g("mouthPucker")
    funnel = g("mouthFunnel")
    # 嘴部整体：撮嘴/嘟嘴前突、左右偏移
    add("MSTR-Mouth", "location", 2, 0.016 * puck + 0.012 * funnel)
    add("MSTR-Mouth", "location", 0, 0.014 * (g("mouthLeft") - g("mouthRight")))

    # 嘴角（按左右分别驱动）
    for side, suf in (("Left", ".L"), ("Right", ".R")):
        smile = g("mouthSmile" + side)
        dimple = g("mouthDimple" + side)
        frown = g("mouthFrown" + side)
        stretch = g("mouthStretch" + side)
        press = g("mouthPress" + side)
        corner_y = 0.028 * smile + 0.006 * dimple - 0.020 * frown - 0.008 * stretch - 0.003 * press
        corner_z = (
            0.022 * smile + 0.024 * dimple + 0.035 * stretch
            - 0.010 * (puck + funnel) - 0.006 * press - 0.008 * frown
        )
        add("ACT-Lips_Corner" + suf, "location", 1, corner_y)
        add("ACT-Lips_Corner" + suf, "location", 2, corner_z)

    # 上下唇
    upper_up = 0.5 * (g("mouthUpperUpLeft") + g("mouthUpperUpRight"))
    lower_down = 0.5 * (g("mouthLowerDownLeft") + g("mouthLowerDownRight"))
    close = g("mouthClose")
    roll_u = g("mouthRollUpper")
    roll_l = g("mouthRollLower")
    shrug_u = g("mouthShrugUpper")
    shrug_l = g("mouthShrugLower")
    sneer_avg = 0.5 * (g("noseSneerLeft") + g("noseSneerRight"))
    add("MSTR-UpperLip", "location", 1, 0.011 * upper_up - 0.006 * close - 0.006 * roll_u - 0.004 * shrug_u + 0.004 * sneer_avg + 0.003 * funnel)
    add("MSTR-LowerLip", "location", 1, -0.011 * lower_down + 0.006 * close + 0.004 * roll_l + 0.004 * shrug_l - 0.003 * funnel - 0.002 * puck)
    add("ACT-Lip_Roll_Upper", "rotation_euler", 0, 0.9 * roll_u)
    add("ACT-Lip_Roll_Lower", "rotation_euler", 0, 0.9 * roll_l)
    add("SK-Lip_Puff_Upper", "location", 1, 0.008 * (funnel + 0.5 * puck))
    add("SK-Lip_Puff_Lower", "location", 1, 0.008 * (funnel + 0.5 * puck))

    # 眉毛
    inner_up = g("browInnerUp")
    for side, suf in (("Left", ".L"), ("Right", ".R")):
        brow_y = 0.012 * inner_up + 0.024 * g("browOuterUp" + side) - 0.026 * g("browDown" + side)
        add("MSTR-Eyebrow" + suf, "location", 1, brow_y)

    # 眼部：眨眼/睁大/眯眼 + 眼球注视
    for side, suf in (("Left", ".L"), ("Right", ".R")):
        blink = g("eyeBlink" + side)
        wide = g("eyeWide" + side)
        squint = 0.7 * g("eyeSquint" + side) + 0.5 * g("cheekSquint" + side)
        add("ACT-Eyelid_Upper" + suf, "rotation_euler", 0, 0.55 * wide - 0.62 * blink - 0.10 * squint)
        add("ACT-Eyelid_Upper" + suf, "location", 1, 0.012 * wide - 0.004 * blink)
        add("ACT-Eyelid_Lower" + suf, "rotation_euler", 0, 0.30 * blink - 0.42 * wide + 0.42 * squint)
        add("ACT-Eyelid_Lower" + suf, "location", 1, 0.006 * squint + 0.004 * blink - 0.008 * wide)

        cheek_sq = g("cheekSquint" + side)
        add("ACT-Cheek_Outer" + suf, "location", 1, 0.03 * cheek_sq)

        # 眼球：水平正向=人物左侧(+X)；垂直正向=向上
        look_up = g("eyeLookUp" + side)
        look_down = g("eyeLookDown" + side)
        look_in = g("eyeLookIn" + side)
        look_out = g("eyeLookOut" + side)
        vertical = 0.22 * (look_up - look_down)
        if side == "Left":
            horiz = 0.22 * (look_out - look_in)
            add("MSTR-Eye" + suf, "rotation_euler", 0, +horiz)
            add("MSTR-Eye" + suf, "rotation_euler", 2, -vertical)
        else:
            horiz = 0.22 * (look_in - look_out)
            add("MSTR-Eye" + suf, "rotation_euler", 0, -horiz)
            add("MSTR-Eye" + suf, "rotation_euler", 2, +vertical)

    # 脸颊鼓起 / 鼻部皱起
    add("SK-Cheek_Puff.L", "location", 1, 0.02 * g("cheekPuff"))
    add("SK-Cheek_Puff.R", "location", 1, 0.02 * g("cheekPuff"))
    for side, suf in (("Left", ".L"), ("Right", ".R")):
        sneer = g("noseSneer" + side)
        add("ACT-Sneer" + suf, "location", 1, 0.018 * sneer)
    add("CTR-Nose_Bottom", "rotation_euler", 0, 0.18 * sneer_avg)
    return out


def _apply_rain(rig, track, gain: float, summary: dict) -> int:
    names = track["names"]
    frames = track["frames"]
    n_frames = len(frames)
    channels: dict[tuple[str, str, int], list[float]] = {}
    for row in frames:
        w = {name: max(0.0, min(1.0, float(row[i]) * gain)) for i, name in enumerate(names)}
        vals = _rain_values(w)
        for key, v in vals.items():
            bone, prop, idx = key
            axis = ("l" if prop == "location" else "r") + "xyz"[idx]
            limits = _RAIN_CLAMP.get(bone, {}).get(axis)
            if limits is not None:
                v = max(limits[0], min(limits[1], v))
            channels.setdefault(key, []).append(v)
    # 补齐每个通道的长度（部分帧可能未出现该键）
    for key in channels:
        if len(channels[key]) < n_frames:
            channels[key].extend([0.0] * (n_frames - len(channels[key])))

    _ensure_xyz(rig)
    action = _create_action(rig, "change_face_expression")
    curves: dict[tuple[str, int], list[float]] = {}
    for (bone, prop, idx), values in channels.items():
        curves[(f'pose.bones["{bone}"].{prop}', idx)] = values
    written = _write_curves(action, rig, curves, n_frames)
    summary["profile"] = "rain"
    summary["target_kind"] = "armature"
    summary["target"] = rig.name
    summary["action"] = action.name
    summary["channels_written"] = written
    summary["bones_mapped"] = sorted({k[0] for k in channels})
    return written


def _ensure_xyz(rig) -> None:
    for pb in rig.pose.bones:
        if pb.rotation_mode != "XYZ":
            pb.rotation_mode = "XYZ"


# ---------------------------------------------------------------------------
# 形态键 profile：把 blendshape 分数按名称写入 Shape Key 的 value
# ---------------------------------------------------------------------------

def _shape_key_targets(track) -> list[tuple[object, object, dict[str, str]]]:
    """返回 [(对象, shape_key_datablock, {key_block名: ARKit名}), ...]。"""
    names = track["names"]
    by_canon, alias_to_arkit = _arkit_table(names)
    targets = []
    for obj in sorted(bpy.data.objects, key=lambda o: o.name):
        if obj.type != "MESH" or obj.data is None:
            continue
        sk = getattr(obj.data, "shape_keys", None)
        if sk is None or not getattr(sk, "key_blocks", None):
            continue
        kb_map: dict[str, str] = {}
        for kb in sk.key_blocks:
            c = _canon(kb.name)
            if c in ("basis", "neutral") or kb.name.startswith("_"):
                continue
            arkit = by_canon.get(c) or alias_to_arkit.get(c)
            if arkit is not None and arkit != "_neutral":
                kb_map[kb.name] = arkit
        if kb_map:
            targets.append((obj, sk, kb_map))
    return targets


def _apply_shape_keys(track, gain: float, summary: dict) -> int:
    names = track["names"]
    frames = track["frames"]
    n_frames = len(frames)
    col = {n: i for i, n in enumerate(names)}
    targets = _shape_key_targets(track)
    if not targets:
        raise RuntimeError("当前 .blend 中没有名称匹配 ARKit 形态键（如 mouthSmileLeft / eyeBlinkLeft）的网格")

    actions: list[str] = []
    target_names: list[str] = []
    mapped: list[str] = []
    used: set[str] = set()
    written = 0
    for obj, sk, kb_map in targets:
        action = _create_action(sk, "change_face_expression", id_type="KEY")
        curves: dict[tuple[str, int], list[float]] = {}
        owner = obj.name
        for kb_name, arkit in kb_map.items():
            ci = col.get(arkit)
            if ci is None:
                continue
            values = [max(0.0, float(row[ci]) * gain) for row in frames]
            curves[(f'key_blocks["{kb_name}"].value', 0)] = values
            mapped.append(f"{owner}:{kb_name}")
            used.add(arkit)
        written += _write_curves(action, sk, curves, n_frames)
        actions.append(action.name)
        target_names.append(owner or "<shape_keys>")

    summary["profile"] = "shape_keys"
    summary["target_kind"] = "shape_keys"
    summary["target"] = ", ".join(target_names)
    summary["actions"] = actions
    summary["action"] = actions[0] if actions else ""
    summary["channels_written"] = written
    summary["mapped"] = mapped
    summary["unmapped"] = [n for n in names if n != "_neutral" and n not in used]
    return written


# ---------------------------------------------------------------------------
# 通用骨骼 profile：expression.mapping 手动映射，或按骨骼名称关键词近似推断
# ---------------------------------------------------------------------------

def _normalize_mapping(mapping: dict) -> dict[str, list[dict]]:
    """校验并规范 expression.mapping：{ARKit名: [通道dict, ...]}。"""
    out: dict[str, list[dict]] = {}
    for arkit, spec in (mapping or {}).items():
        items = spec if isinstance(spec, list) else [spec]
        for item in items:
            if not isinstance(item, dict):
                continue
            bone = item.get("bone") or item.get("bone_name")
            prop = str(item.get("property") or item.get("prop") or "rotation_euler")
            if not bone or prop not in ("location", "rotation_euler", "rotation_quaternion", "scale"):
                continue
            out.setdefault(str(arkit), []).append(
                {
                    "bone": str(bone),
                    "property": prop,
                    "index": int(item.get("index", 0) or 0),
                    "scale": float(item.get("scale", 1.0) if item.get("scale", 1.0) is not None else 1.0),
                    "offset": float(item.get("offset", 0.0) or 0.0),
                }
            )
    return out


def _infer_mapping(rig) -> dict[str, list[dict]]:
    """按骨骼命名关键词对常见人脸骨骼做保守推断（轴向/幅度因骨架而异）。"""
    mapping: dict[str, list[dict]] = {}

    def add(arkit: str, bone: str, prop: str, index: int, scale: float) -> None:
        mapping.setdefault(arkit, []).append(
            {"bone": bone, "property": prop, "index": index, "scale": scale, "offset": 0.0}
        )

    def side_of(canon: str) -> str:
        if canon.endswith("l") or canon.endswith("left"):
            return "Left"
        if canon.endswith("r") or canon.endswith("right"):
            return "Right"
        return ""

    # 只考虑常见的主控骨骼命名前缀，避免把 DEF-/TAN-/MCH- 等变形与辅助骨骼全部卷入
    control_prefixes = (
        "mstr", "ctrl", "ctr", "act", "sk", "jaw", "face", "facial",
        "eye", "eyelid", "brow", "lip", "mouth", "cheek", "nose",
    )
    for pb in rig.pose.bones:
        b = pb.name
        c = re.sub(r"[^a-z0-9]", "", b.lower())
        if not c.startswith(control_prefixes):
            continue
        side = side_of(c)
        if "jaw" in c:
            add("jawOpen", b, "rotation_euler", 0, 0.5)
            add("jawLeft", b, "rotation_euler", 2, -0.2)
            add("jawRight", b, "rotation_euler", 2, 0.2)
        elif "eyelid" in c or "eyelash" in c or ("lid" in c and "eyelid" in c):
            if "upper" in c:
                for s in (["Left", "Right"] if side == "" else [side]):
                    add("eyeBlink" + s, b, "rotation_euler", 0, -0.6)
                    add("eyeWide" + s, b, "rotation_euler", 0, 0.4)
            elif "lower" in c:
                for s in (["Left", "Right"] if side == "" else [side]):
                    add("eyeBlink" + s, b, "rotation_euler", 0, 0.25)
                    add("eyeWide" + s, b, "rotation_euler", 0, -0.3)
        elif "brow" in c:
            for s in (["Left", "Right"] if side == "" else [side]):
                add("browInnerUp", b, "location", 1, 0.012)
                add("browOuterUp" + s, b, "location", 1, 0.024)
                add("browDown" + s, b, "location", 1, -0.024)
        elif ("corner" in c or "angle" in c) and ("mouth" in c or "lip" in c):
            for s in (["Left", "Right"] if side == "" else [side]):
                add("mouthSmile" + s, b, "location", 1, 0.028)
                add("mouthSmile" + s, b, "location", 2, 0.022)
                add("mouthFrown" + s, b, "location", 1, -0.02)
                add("mouthStretch" + s, b, "location", 2, 0.03)
        elif ("eye" in c or c in ("eyel", "eyer")) and "brow" not in c and "lid" not in c and "lash" not in c and "iris" not in c and "pupil" not in c:
            for s in (["Left", "Right"] if side == "" else [side]):
                add("eyeLookUp" + s, b, "rotation_euler", 2, 0.2)
                add("eyeLookDown" + s, b, "rotation_euler", 2, -0.2)
                add("eyeLookOut" + s, b, "rotation_euler", 0, 0.2)
                add("eyeLookIn" + s, b, "rotation_euler", 0, -0.2)
        elif "lip" in c or "mouth" in c:
            if "upper" in c:
                add("mouthUpperUpLeft", b, "location", 1, 0.011)
                add("mouthUpperUpRight", b, "location", 1, 0.011)
            elif "lower" in c:
                add("mouthLowerDownLeft", b, "location", 1, -0.011)
                add("mouthLowerDownRight", b, "location", 1, -0.011)
        elif "cheek" in c:
            add("cheekPuff", b, "location", 1, 0.02)
        elif "nose" in c or "nostril" in c:
            add("noseSneerLeft", b, "location", 1, 0.015)
            add("noseSneerRight", b, "location", 1, 0.015)
    return mapping


def _apply_bones(rig, track, gain: float, mapping_raw: dict, summary: dict) -> int:
    names = track["names"]
    frames = track["frames"]
    n_frames = len(frames)
    col = {n: i for i, n in enumerate(names)}
    bone_names = {pb.name for pb in rig.pose.bones}

    manual = _normalize_mapping(mapping_raw or {})
    if manual:
        mapping = manual
        summary["mapping_source"] = "manual"
    else:
        mapping = _infer_mapping(rig)
        summary["mapping_source"] = "inferred"
        summary.setdefault("warnings", []).append(
            "通用骨骼 profile 使用骨骼名称关键词近似推断，轴向与幅度因骨架而异，效果可能不理想；"
            "建议在配置 expression.mapping 中手动指定通道映射"
        )
    if not mapping:
        raise RuntimeError("无法从骨架推断面部骨骼映射，请在配置 expression.mapping 中手动配置（见 README）")

    mapped: list[str] = []
    missing_bones: list[str] = []
    channels: dict[tuple[str, str, int], list[float]] = {}
    by_canon, _ = _arkit_table(names)
    for arkit, items in mapping.items():
        ci = col.get(arkit)
        if ci is None:
            # 也允许配置里用别名（如 smileLeft）指向标准 ARKit 名
            arkit_real = by_canon.get(_canon(arkit))
            if arkit_real is None:
                summary.setdefault("warnings", []).append(f"映射项 {arkit} 不在表情轨道中，已忽略")
                continue
            ci = col[arkit_real]
        for item in items:
            bone = item["bone"]
            if bone not in bone_names:
                if bone not in missing_bones:
                    missing_bones.append(bone)
                continue
            key = (bone, item["property"], item["index"])
            values = channels.setdefault(key, [0.0] * n_frames)
            for i, row in enumerate(frames):
                v = max(0.0, float(row[ci]) * gain)
                values[i] += v * item["scale"] + item["offset"]
            mapped.append(f"{arkit}->{bone}.{item['property']}[{item['index']}]")

    if missing_bones:
        summary.setdefault("warnings", []).append(f"以下映射骨骼在骨架中不存在：{', '.join(missing_bones)}")
    if not channels:
        raise RuntimeError("映射后的通道为空：请检查 expression.mapping 中的 bone 名称是否存在于骨架")

    _ensure_xyz(rig)
    action = _create_action(rig, "change_face_expression")
    curves: dict[tuple[str, int], list[float]] = {}
    for (bone, prop, idx), values in channels.items():
        curves[(f'pose.bones["{bone}"].{prop}', idx)] = values
    written = _write_curves(action, rig, curves, n_frames)

    summary["profile"] = "bones"
    summary["target_kind"] = "armature"
    summary["target"] = rig.name
    summary["action"] = action.name
    summary["channels_written"] = written
    summary["mapped"] = mapped
    summary["bones_mapped"] = sorted({k[0] for k in channels})
    summary["unmapped"] = [n for n in names if n != "_neutral" and n not in mapping]
    return written


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def _find_armatures() -> list:
    return [o for o in bpy.data.objects if o.type == "ARMATURE" and getattr(o, "pose", None) is not None]


def _find_rain_rig():
    for rig in _find_armatures():
        bones = {pb.name for pb in rig.pose.bones}
        if all(name in bones for name in _RAIN_SIGNATURE):
            return rig
    return None


def _detect_profile(track) -> str:
    if _find_rain_rig() is not None:
        return "rain"
    if _shape_key_targets(track):
        return "shape_keys"
    if _find_armatures():
        return "bones"
    raise RuntimeError(
        "无法在当前 .blend 中识别可驱动的角色：既没有 Rain v3 面部控制器骨架，"
        "也没有 ARKit 命名形态键，也没有可用骨架"
    )


def _setup_scene(track) -> dict:
    fps = float(track.get("fps") or 30.0)
    if fps <= 0:
        fps = 30.0
    n_frames = len(track.get("frames") or [])
    fps_int = max(1, int(round(fps)))
    scene = bpy.context.scene
    scene.render.fps = fps_int
    scene.render.fps_base = fps_int / fps
    scene.frame_start = 1
    scene.frame_end = max(1, n_frames)
    scene.frame_current = 1
    return {
        "fps": fps,
        "fps_int": fps_int,
        "fps_base": scene.render.fps_base,
        "frame_start": scene.frame_start,
        "frame_end": scene.frame_end,
    }


def main() -> int:
    args = _parse_args()
    summary_path = Path(args.summary)
    summary: dict = {"ok": False, "input": args.input, "output": args.output}
    try:
        track_path = Path(args.track)
        if not track_path.is_file():
            raise FileNotFoundError(f"找不到表情轨道文件：{track_path}")
        with open(track_path, "r", encoding="utf-8") as f:
            track = json.load(f)
        if not track.get("names") or not track.get("frames"):
            raise ValueError("表情轨道为空（没有可用帧）")
        input_blend = Path(args.input)
        if not input_blend.is_file():
            raise FileNotFoundError(f"找不到 Blender 文件：{input_blend}")

        mapping_raw: dict = {}
        if args.mapping:
            p = Path(args.mapping)
            if p.is_file():
                with open(p, "r", encoding="utf-8") as f:
                    mapping_raw = json.load(f) or {}
            else:
                mapping_raw = json.loads(args.mapping) or {}
        gain = float(args.gain if args.gain is not None else 1.0)

        bpy.ops.wm.open_mainfile(filepath=str(input_blend), load_ui=False)
        profile = args.profile or "auto"
        if profile == "auto":
            profile = _detect_profile(track)
        if profile not in ("rain", "shape_keys", "bones"):
            raise ValueError(f"未知 profile：{profile}（可选 rain / shape_keys / bones / auto）")

        summary.setdefault("warnings", [])
        summary["profile"] = profile
        summary["source_frames"] = len(track["frames"])
        summary["source_detected"] = int(sum(track.get("detected") or []))
        summary["source_fps"] = float(track.get("fps") or 0.0)

        if profile == "rain":
            rig = _find_rain_rig()
            if rig is None:
                raise RuntimeError("当前 .blend 中没有 Rain v3 面部控制器骨架（缺少 MSTR-Jaw 等骨骼）")
            _apply_rain(rig, track, gain, summary)
        elif profile == "shape_keys":
            _apply_shape_keys(track, gain, summary)
        else:
            rigs = _find_armatures()
            if not rigs:
                raise RuntimeError("当前 .blend 中没有骨架对象")
            rig = rigs[0]
            if mapping_raw:
                # 手动映射中指定了骨架名时优先按名字选
                for r in rigs:
                    if r.name == mapping_raw.get("_rig") or r.name == mapping_raw.get("rig"):
                        rig = r
                        break
            _apply_bones(rig, track, gain, mapping_raw, summary)

        scene_info = _setup_scene(track)
        summary.update(scene_info)

        out_path = Path(args.output)
        if not out_path.is_absolute():
            out_path = Path.cwd() / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # 外部贴图等路径转为绝对路径，保证另存后仍能正确加载
        try:
            bpy.ops.file.make_paths_absolute()
        except Exception:
            pass
        bpy.ops.wm.save_as_mainfile(filepath=str(out_path), check_existing=False, relative_remap=False)
        summary["output"] = str(out_path)
        summary["ok"] = True
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return 0
    except Exception as exc:  # noqa: BLE001
        summary["ok"] = False
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()
        try:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
        print(f"[blender_apply] 失败：{summary['error']}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

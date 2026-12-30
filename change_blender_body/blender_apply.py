"""Blender 端脚本：把 GNM 全身动作 + 表情轨道写成一个原生 GNM BODY 的 .blend 文件。

可运行方式：
- `bpy` 模块：python blender_apply.py -- --track ... --data ... --output ... --summary ...
- Blender 可执行：blender --background --python blender_apply.py -- ...

脚本只依赖 bpy 与 numpy/标准库。网格、蒙皮权重、骨架与表情基由宿主通过 npz
传入（--data），轨道 JSON 为 change_blender_body 生成的 BodyMotionTrack。

约定（与 GNM 数学定义一致）：
- 每根骨骼的静止朝向矩阵 = bone_aligned_template_joint_orientations[j]（B_j），
  骨骼 head = template_joint_positions[j]。
- pose bone 的 rotation_quaternion = 旋转向量 r_j 的四元数（已在骨骼对齐局部系）。
- hips 骨骼的 location = B_hips^T @ translation（translation 为根世界位移）。
- 表情形态键：Basis + 每个活跃 PCA 分量拆成正/负两个 shape key（Blender 的
  ShapeKey.value 硬限制在 [0,1]，而 GNM PCA 系数有正有负且常超过 1）。
  键名 <表达式名>_pos / <表达式名>_neg，几何 delta = ±expression_basis[k] × 该键峰值，
  动画曲线值 = 归一化后的正/负分量 ∈ [0,1]，两者相乘精确还原 系数 × gain × basis[k]。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

try:
    import bpy
except Exception as exc:  # noqa: BLE001
    bpy = None
    _BPY_IMPORT_ERROR = exc
else:
    _BPY_IMPORT_ERROR = None

INTERP_LINEAR = 1


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[1:]
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    p = argparse.ArgumentParser()
    p.add_argument("--track", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--gain", type=float, default=1.0)
    return p.parse_args(argv)


def _create_action(id_block, name: str, id_type: str = "OBJECT") -> "bpy.types.Action":
    """在 Blender 4.4+/5.x 分层 Action API 下创建并绑定动作。"""
    ad = id_block.animation_data or id_block.animation_data_create()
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
                slot = action.slots.new(id_type=id_type, name=str(id_block.name))
                ad.action_slot = slot
        except Exception:
            pass
    return action


def _write_curves(action, id_block, curves: dict[tuple[str, int], np.ndarray], frames: int) -> int:
    """把 {通道: 每帧值数组} 批量写入 F-Curve，返回写入的曲线数。"""
    written = 0
    for (data_path, index), values in curves.items():
        if values is None or len(values) == 0:
            continue
        vals = np.asarray(values, dtype=np.float64)
        if float(np.max(np.abs(vals))) < 1e-5:
            continue
        if not hasattr(action, "fcurve_ensure_for_datablock"):
            raise RuntimeError("需要 Blender 4.4+ / bpy 5.x（分层 Action API 不可用）")
        group_name = ""
        q1 = data_path.find('"')
        if q1 >= 0:
            q2 = data_path.find('"', q1 + 1)
            if q2 > q1:
                group_name = data_path[q1 + 1:q2]
        fc = action.fcurve_ensure_for_datablock(id_block, data_path, index=index, group_name=group_name)
        n = len(vals)
        fc.keyframe_points.add(n)
        kps = fc.keyframe_points
        co = np.empty(n * 2, dtype=np.float32)
        co[0::2] = np.arange(1, n + 1, dtype=np.float32)
        co[1::2] = vals.astype(np.float32)
        kps.foreach_set("co", co)
        kps.foreach_set("interpolation", np.full(n, INTERP_LINEAR, dtype=np.int32))
        try:
            kps.foreach_set("handle_left_type", np.zeros(n, dtype=np.int32))
            kps.foreach_set("handle_right_type", np.zeros(n, dtype=np.int32))
        except Exception:
            pass
        fc.update()
        written += 1
    return written


def _rotvecs_to_quats(rotvecs: np.ndarray) -> np.ndarray:
    """(F, J, 3) 旋转向量 → (F, J, 4) 四元数（w, x, y, z），并做时间连续性翻转。"""
    r = np.asarray(rotvecs, dtype=np.float64)
    theta = np.linalg.norm(r, axis=-1, keepdims=True)
    half = 0.5 * theta
    small = theta < 1e-8
    safe_theta = np.where(small, 1.0, theta)
    scale = np.where(small, 0.5 - theta * theta / 48.0, np.sin(half) / safe_theta)
    w = np.cos(half)
    xyz = r * scale
    quats = np.concatenate([w, xyz], axis=-1)  # wxyz
    f = quats.shape[0]
    for t in range(1, f):
        dots = np.sum(quats[t] * quats[t - 1], axis=1)
        flip = dots < 0
        if np.any(flip):
            quats[t, flip] *= -1.0
    return quats


def _build_mesh(collection, verts: np.ndarray, tris: np.ndarray):
    n_verts = int(verts.shape[0])
    n_polys = int(tris.shape[0])
    mesh = bpy.data.meshes.new("GNM_BodyMesh")
    mesh.vertices.add(n_verts)
    mesh.vertices.foreach_set("co", np.ascontiguousarray(verts, dtype=np.float32).ravel())
    mesh.loops.add(n_polys * 3)
    mesh.loops.foreach_set(
        "vertex_index", np.ascontiguousarray(tris.reshape(-1), dtype=np.int32)
    )
    mesh.polygons.add(n_polys)
    mesh.polygons.foreach_set(
        "loop_start", np.arange(0, n_polys * 3, 3, dtype=np.int32)
    )
    mesh.polygons.foreach_set("loop_total", np.full(n_polys, 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    try:
        mesh.polygons.foreach_set("use_smooth", np.ones(n_polys, dtype=bool))
        mesh.update()
    except Exception:
        pass
    mesh.validate(clean_customdata=False)

    obj = bpy.data.objects.new("GNM_Body", mesh)
    collection.objects.link(obj)

    mat = bpy.data.materials.new("GNM_Skin")
    mat.use_nodes = True
    try:
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.72, 0.55, 0.47, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.65
    except Exception:
        pass
    mesh.materials.append(mat)
    return obj, mesh


def _build_armature(collection, joint_names, parents, rest, B):
    arm = bpy.data.armatures.new("GNM_BodyRigData")
    rig = bpy.data.objects.new("GNM_BodyRig", arm)
    collection.objects.link(rig)

    # 每个关节骨骼长度：到最近子关节的距离，叶子节点取 0.04 m
    n_joints = len(joint_names)
    lengths = np.full(n_joints, 0.04, dtype=np.float64)
    children = {j: [] for j in range(n_joints)}
    for j, p in enumerate(parents):
        if 0 <= p < n_joints:
            children[p].append(j)
    for j in range(n_joints):
        if children[j]:
            d = [float(np.linalg.norm(rest[c] - rest[j])) for c in children[j]]
            lengths[j] = max(min(max(d), 0.25), 0.02)

    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        edit_bones = arm.edit_bones
        for j, name in enumerate(joint_names):
            eb = edit_bones.new(str(name))
            head = rest[j]
            y_axis = B[j][:, 1]
            eb.head = (float(head[0]), float(head[1]), float(head[2]))
            tail = head + y_axis * lengths[j]
            eb.tail = (float(tail[0]), float(tail[1]), float(tail[2]))
            eb.align_roll((float(B[j][0, 2]), float(B[j][1, 2]), float(B[j][2, 2])))
            eb.use_deform = True
        for j, name in enumerate(joint_names):
            p = int(parents[j])
            if 0 <= p < n_joints:
                edit_bones[str(name)].parent = edit_bones[str(joint_names[p])]
                edit_bones[str(name)].use_connect = False
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    # 校验骨骼静止朝向与 B_j 的一致性
    max_err = 0.0
    for j, name in enumerate(joint_names):
        bone = arm.bones.get(str(name))
        if bone is None:
            continue
        m3 = np.array(bone.matrix_local, dtype=np.float64)[:3, :3]
        err = float(np.abs(m3 - B[j]).max())
        max_err = max(max_err, err)
    return rig, arm, max_err


def _assign_weights(obj, joint_names, weights: np.ndarray):
    for j, name in enumerate(joint_names):
        vg = obj.vertex_groups.new(name=str(name))
        w = weights[j]
        nz = np.nonzero(w > 1e-4)[0]
        for i in nz:
            vg.add([int(i)], float(w[i]), "REPLACE")


def _build_shape_keys(obj, verts: np.ndarray, basis: np.ndarray, names, gain: float,
                      coefficients: np.ndarray | None, summary: dict) -> tuple[int, int]:
    """创建 Basis + 表情形态键，返回 (形态键数, 写入曲线数)。

    Blender 的 ShapeKey.value 硬限制为 [0,1]（且不可为负），所以每个选中的 PCA
    分量按正/负部分拆成两个形态键，几何按该键的时间峰值放大，曲线值归一化到 [0,1]。
    """
    obj.shape_key_add(name="Basis", from_mix=False)
    n_keys = int(basis.shape[0])
    summary["shape_keys"] = []
    summary["shape_key_meta"] = []
    summary["expression_keys_total"] = 0
    summary["expression_keys_animated"] = 0
    if n_keys == 0 or coefficients is None or coefficients.size == 0:
        return 0, 0
    key = obj.data.shape_keys
    if key is None:
        return 0, 0

    curves: dict[tuple[str, int], np.ndarray] = {}
    created: list[str] = []
    meta: list[dict] = []
    for k in range(n_keys):
        name = str(names[k])
        vals = np.asarray(coefficients[:, k], dtype=np.float64) * gain
        pos = np.maximum(vals, 0.0)
        neg = np.maximum(-vals, 0.0)
        delta = basis[k] if basis.size else None
        parts = (
            ("_pos", float(pos.max()) if pos.size else 0.0, 1.0, pos),
            ("_neg", float(neg.max()) if neg.size else 0.0, -1.0, neg),
        )
        for suffix, amp, sign, curve_vals in parts:
            if amp < 1e-5:
                continue
            key_name = f"{name}{suffix}"
            kb = obj.shape_key_add(name=key_name, from_mix=False)
            kb.value = 0.0
            if delta is not None:
                co = np.ascontiguousarray(verts + delta * (sign * amp), dtype=np.float32)
                kb.data.foreach_set("co", co.ravel())
            curves[(f'key_blocks["{key_name}"].value', 0)] = curve_vals / amp
            created.append(key_name)
            meta.append({"shape_key": key_name, "expression": name, "sign": int(sign), "amplitude": amp})

    written = 0
    if curves:
        action = _create_action(key, "GNM_BodyExpression", "KEY")
        written = _write_curves(action, key, curves, coefficients.shape[0])
    summary["shape_keys"] = created
    summary["shape_key_meta"] = meta
    summary["expression_keys_total"] = len(created)
    summary["expression_keys_animated"] = len(created)
    return len(created), written


def _animate_rig(rig, arm, joint_names, rest, B, rotations: np.ndarray,
                 translation: np.ndarray, gain_bones: float = 1.0) -> tuple[int, int]:
    """写入骨架动作，返回 (写入曲线数, 动画骨骼数)。"""
    n_frames = int(rotations.shape[0])
    n_joints = len(joint_names)
    for pb in rig.pose.bones:
        pb.rotation_mode = "QUATERNION"

    action = _create_action(rig, "GNM_BodyMotion", "OBJECT")
    curves: dict[tuple[str, int], np.ndarray] = {}

    hips_idx = 0
    hips_name = str(joint_names[hips_idx])
    if translation is not None and translation.size:
        loc = translation.astype(np.float64) @ B[hips_idx]  # B^T @ t
        for axis in range(3):
            curves[(f'pose.bones["{hips_name}"].location', axis)] = loc[:, axis]

    quats = _rotvecs_to_quats(rotations * gain_bones)
    animated_bones = 0
    for j, name in enumerate(joint_names):
        q = quats[:, j, :]  # (F, 4) wxyz
        if float(np.max(np.abs(q - np.array([1.0, 0.0, 0.0, 0.0])))) < 1e-5:
            continue
        animated_bones += 1
        for axis in range(4):
            curves[(f'pose.bones["{name}"].rotation_quaternion', axis)] = q[:, axis]

    written = _write_curves(action, rig, curves, n_frames)
    return written, animated_bones


def main() -> int:
    args = _parse_args()
    summary_path = Path(args.summary)
    summary: dict = {"ok": False, "output": args.output}
    try:
        if bpy is None:
            raise RuntimeError(f"无法导入 bpy：{_BPY_IMPORT_ERROR}")
        data_path = Path(args.data)
        track_path = Path(args.track)
        if not data_path.is_file():
            raise FileNotFoundError(f"找不到网格/骨架数据：{data_path}")
        if not track_path.is_file():
            raise FileNotFoundError(f"找不到动作轨道文件：{track_path}")
        t0 = time.time()

        data = np.load(str(data_path), allow_pickle=False)
        verts = np.asarray(data["template_vertices"], dtype=np.float32)
        tris = np.asarray(data["triangles"], dtype=np.int32)
        weights = np.asarray(data["skinning_weights"], dtype=np.float32)
        joint_names = [str(x) for x in data["joint_names"].tolist()]
        parents = [int(x) for x in data["joint_parents"].tolist()]
        rest = np.asarray(data["rest_joints"], dtype=np.float64)
        B = np.asarray(data["bone_orientations"], dtype=np.float64)
        expr_basis = np.asarray(data["expression_basis"], dtype=np.float32)
        expr_names = [str(x) for x in data["expression_names"].tolist()]
        expr_indices = [int(x) for x in data["expression_indices"].tolist()]

        with open(track_path, "r", encoding="utf-8") as f:
            track = json.load(f)
        frames = track.get("frames") or []
        if not frames:
            raise ValueError("动作轨道为空（没有可用帧）")
        n_frames = len(frames)
        fps = float(track.get("fps") or 30.0)
        gain = float(args.gain if args.gain is not None else 1.0)

        rotations = np.asarray([fr["rotations"] for fr in frames], dtype=np.float32)
        translation = np.asarray([fr["translation"] for fr in frames], dtype=np.float32)
        expression = np.asarray([fr["expression"] for fr in frames], dtype=np.float32)
        if rotations.shape[1] != len(joint_names):
            raise ValueError(
                f"轨道关节数 {rotations.shape[1]} 与模型关节数 {len(joint_names)} 不一致"
            )
        if expression.shape[1] != len(track.get("expression_names") or []):
            raise ValueError("轨道表情维度与 expression_names 长度不一致")
        # 按 expr_indices 取选中列（必须落在轨道表情维度内）
        e_dim = expression.shape[1]
        valid = [i for i in expr_indices if 0 <= i < e_dim]
        if len(valid) != len(expr_indices):
            raise ValueError("选中表情索引超出轨道表情维度")
        coefficients = expression[:, valid] if valid else np.zeros((n_frames, 0), dtype=np.float32)

        summary["warnings"] = []

        # 重建空场景
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        collection = scene.collection

        obj, mesh = _build_mesh(collection, verts, tris)
        summary["mesh_vertices"] = int(verts.shape[0])
        summary["mesh_triangles"] = int(tris.shape[0])
        summary["mesh_object"] = obj.name

        _assign_weights(obj, joint_names, weights)

        rig, arm, orient_err = _build_armature(collection, joint_names, parents, rest, B)
        summary["joints"] = len(joint_names)
        summary["bone_orientation_max_error"] = orient_err
        if orient_err > 1e-3:
            summary["warnings"].append(f"骨骼静止朝向与 GNM B_j 偏差 {orient_err:.2e}")

        mod = obj.modifiers.new("Armature", "ARMATURE")
        mod.object = rig
        mod.use_vertex_groups = True
        obj.parent = rig

        n_keys, expr_written = _build_shape_keys(
            obj, verts, expr_basis, expr_names, gain, coefficients, summary
        )
        summary["selected_expression_dim"] = len(expr_names)
        summary["expression_keys_total"] = n_keys
        summary["expression_keys_animated"] = summary.get("expression_keys_animated", 0)

        motion_written, animated_bones = _animate_rig(
            rig, arm, joint_names, rest, B, rotations, translation
        )
        summary["motion_curves"] = motion_written
        summary["animated_bones"] = animated_bones
        summary["expression_curves"] = expr_written

        # 场景帧率/帧范围（帧从 1 开始）
        if fps <= 0:
            fps = 30.0
        fps_int = max(1, int(round(fps)))
        scene.render.fps = fps_int
        scene.render.fps_base = fps_int / fps
        scene.frame_start = 1
        scene.frame_end = max(1, n_frames)
        scene.frame_current = 1

        summary["source_frames"] = n_frames
        summary["fps"] = fps
        summary["fps_int"] = fps_int
        summary["fps_base"] = scene.render.fps_base
        summary["frame_start"] = scene.frame_start
        summary["frame_end"] = scene.frame_end
        summary["body_detected_frames"] = int(sum(1 for fr in frames if fr.get("body_detected")))
        summary["face_detected_frames"] = int(sum(1 for fr in frames if fr.get("face_detected")))

        out_path = Path(args.output)
        if not out_path.is_absolute():
            out_path = Path.cwd() / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(out_path), check_existing=False, relative_remap=False)
        summary["output"] = str(out_path)
        summary["elapsed"] = round(time.time() - t0, 2)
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

"""人体动作提取：MediaPipe Pose + Face Landmarker → GNM 控制关节旋转（解析拟合）。

每帧输出：
- rotations: (64, 3) 各控制关节在骨骼对齐局部坐标系下的旋转向量（弧度）
- translation: (3,) 根节点（hips）世界位移，本实现固定为 0（人体系世界坐标以 hips 为中心）
- expression: (383,) GNM 表情 PCA 系数
- body_detected / face_detected: 该帧是否检测到人体 / 人脸
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

import numpy as np

from .config import ConfigNode
from .expressions import ExpressionPipeline
from .model import BodyModel


@contextlib.contextmanager
def _quiet_native_stderr():
    """临时把 C 层 stderr 重定向到 devnull（MediaPipe/LiteRT 的 INFO 日志环境变量无法抑制）。"""
    try:
        fd = sys.stderr.fileno()
        saved = os.dup(fd)
    except Exception:
        yield
        return
    devnull = None
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, fd)
        yield
    finally:
        try:
            os.dup2(saved, fd)
        except Exception:
            pass
        for handle in (saved, devnull):
            if handle is not None:
                try:
                    os.close(handle)
                except Exception:
                    pass


def _min_rot(a, b) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return np.eye(3)
    a = a / na
    b = b / nb
    c = np.cross(a, b)
    dot = float(np.dot(a, b))
    s = np.linalg.norm(c)
    if s < 1e-8:
        if dot > 0:
            return np.eye(3)
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        axis = axis / np.linalg.norm(axis)
        return Rotation.from_rotvec(axis * np.pi).as_matrix()
    axis = c / s
    return Rotation.from_rotvec(axis * np.arctan2(s, dot)).as_matrix()


def _frame_rot(a0, b0, at, bt) -> np.ndarray:
    def frame(a, b):
        a = a / (np.linalg.norm(a) + 1e-12)
        b = b - a * np.dot(a, b)
        b = b / (np.linalg.norm(b) + 1e-12)
        c = np.cross(a, b)
        return np.column_stack([a, b, c])

    F0 = frame(np.asarray(a0, dtype=np.float64), np.asarray(b0, dtype=np.float64))
    Ft = frame(np.asarray(at, dtype=np.float64), np.asarray(bt, dtype=np.float64))
    return Ft @ F0.T


# MediaPipe Pose 世界关键点索引
_IDX = {
    "nose": 0, "eye_l": 2, "eye_r": 5,
    "shoulder_l": 11, "shoulder_r": 12, "elbow_l": 13, "elbow_r": 14,
    "wrist_l": 15, "wrist_r": 16, "pinky_l": 17, "pinky_r": 18, "index_l": 19, "index_r": 20,
    "hip_l": 23, "hip_r": 24, "knee_l": 25, "knee_r": 26, "ankle_l": 27, "ankle_r": 28,
    "foot_l": 31, "foot_r": 32,
}


class BodyPoseExtractor:
    """逐帧提取 GNM 全身控制关节旋转 + 表情 PCA 系数。"""

    def __init__(self, cfg: ConfigNode, model: BodyModel | None = None, gain: float | None = None):
        self.cfg = cfg
        self.model = model or BodyModel()
        bcfg = cfg.get("body") or {}
        ecfg = cfg.get("expression") or {}
        cfg_ecfg = dict(ecfg)
        if gain is not None:
            cfg_ecfg["gain"] = float(gain)
        self.expr = ExpressionPipeline(self.model, cfg_ecfg)

        self.min_visibility = float(bcfg.get("min_visibility", 0.35) or 0.35)
        alpha_val = bcfg.get("smooth_alpha", 0.5)
        self.smooth_alpha = max(0.0, min(0.95, float(0.5 if alpha_val is None else alpha_val)))
        decay_val = bcfg.get("lost_decay", 0.85)
        self.lost_decay = max(0.0, min(1.0, float(0.85 if decay_val is None else decay_val)))
        self.lost_hold_frames = int(bcfg.get("lost_hold_frames", 5) or 0)

        os.environ.setdefault("GLOG_minloglevel", "3")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._vision = vision

        pose_path = Path(cfg.paths.pose_landmarker_model)
        if not pose_path.is_file():
            raise FileNotFoundError(
                f"缺少 MediaPipe Pose Landmarker 模型：{pose_path}（运行 change_blender_body download-models 下载）"
            )
        pose_options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(pose_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=float(bcfg.get("min_pose_detection_confidence", 0.5)),
            min_pose_presence_confidence=float(bcfg.get("min_pose_presence_confidence", 0.5)),
            min_tracking_confidence=float(bcfg.get("min_tracking_confidence", 0.5)),
        )
        with _quiet_native_stderr():
            self._pose = vision.PoseLandmarker.create_from_options(pose_options)
        self._face = None

        face_path = Path(cfg.paths.face_landmarker_model)
        if face_path.is_file():
            face_options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(face_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=float(ecfg.get("min_detection_confidence", 0.5)),
                min_face_presence_confidence=float(ecfg.get("min_presence_confidence", 0.5)),
                min_tracking_confidence=float(ecfg.get("min_tracking_confidence", 0.5)),
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            with _quiet_native_stderr():
                self._face = vision.FaceLandmarker.create_from_options(face_options)

        # 平滑状态
        self._prev_q: np.ndarray | None = None  # (64, 4) xyzw
        self._last_rots = np.zeros((self.model.num_joints, 3), dtype=np.float32)
        self._has_pose = False
        self._lost_pose = 0
        self._last_ts = -1
        self.warnings: list[str] = []
        if self._face is None:
            self.warnings.append(f"未找到人脸模型 {face_path}，将跳过表情与头部旋转提取")

        # 预取骨架常量，减少重复索引
        self._rest = self.model.rest
        self._B = self.model.bone_orientations
        self._parents = self.model.parents
        self._idx = self.model.joint_index
        self._num_joints = self.model.num_joints

    def reset(self) -> None:
        self.expr.reset()
        self._prev_q = None
        self._last_rots = np.zeros((self._num_joints, 3), dtype=np.float32)
        self._has_pose = False
        self._lost_pose = 0
        self._last_ts = -1

    def close(self) -> None:
        with _quiet_native_stderr():
            for landmarker in (self._pose, self._face):
                if landmarker is not None:
                    try:
                        landmarker.close()
                    except Exception:
                        pass
            self._pose = None
            self._face = None

    # ------------------------------------------------------------------ fit
    def _fit_pose(self, pts: np.ndarray, vis: np.ndarray, head_rot: np.ndarray | None):
        from scipy.spatial.transform import Rotation

        rest = self._rest
        B = self._B
        idx = self._idx
        min_vis = self.min_visibility
        P = pts + np.array([0.0, rest[idx["hips"], 1], 0.0])

        def ok(*ids):
            return all(vis[i] >= min_vis for i in ids)

        Wt: dict[int, np.ndarray] = {}
        sL, sR, hL, hR = _IDX["shoulder_l"], _IDX["shoulder_r"], _IDX["hip_l"], _IDX["hip_r"]

        if ok(sL, sR, hL, hR):
            h0 = rest[idx["left_leg"]] - rest[idx["right_leg"]]
            sm0 = (rest[idx["left_arm"]] + rest[idx["right_arm"]]) / 2.0
            up0 = sm0 - rest[idx["hips"]]
            W_hips = _frame_rot(
                h0, up0, P[hL] - P[hR], (P[sL] + P[sR]) / 2.0 - (P[hL] + P[hR]) / 2.0
            )
        elif ok(sL, sR):
            s0 = rest[idx["left_arm"]] - rest[idx["right_arm"]]
            W_hips = _min_rot(s0, P[sL] - P[sR])
        else:
            W_hips = np.eye(3)
        Wt[idx["hips"]] = W_hips

        if ok(sL, sR, hL, hR):
            s0 = rest[idx["left_arm"]] - rest[idx["right_arm"]]
            sm0 = (rest[idx["left_arm"]] + rest[idx["right_arm"]]) / 2.0
            up0s = sm0 - rest[idx["hips"]]
            W_spine3 = _frame_rot(
                s0, up0s, P[sL] - P[sR], (P[sL] + P[sR]) / 2.0 - (P[hL] + P[hR]) / 2.0
            )
        elif ok(sL, sR):
            s0 = rest[idx["left_arm"]] - rest[idx["right_arm"]]
            W_spine3 = _min_rot(s0, P[sL] - P[sR])
        else:
            W_spine3 = W_hips
        Wt[idx["spine_3"]] = W_spine3

        def set_chain(j_arm, j_elbow, j_hand, j_fingertip, s_i, e_i, w_i, p_i, t_i):
            ja, je, jh = idx[j_arm], idx[j_elbow], idx[j_hand]
            if ok(s_i, e_i):
                Wt[ja] = _min_rot(rest[je] - rest[ja], P[e_i] - P[s_i])
            if ok(e_i, w_i) and ja in Wt:
                Wt[je] = _min_rot(rest[jh] - rest[je], P[w_i] - P[e_i])
            if ok(w_i, p_i, t_i):
                hand_t = (P[p_i] + P[t_i]) / 2.0 - P[w_i]
                Wt[jh] = _min_rot(rest[idx[j_fingertip]] - rest[jh], hand_t)

        set_chain("left_arm", "left_elbow", "left_hand", "left_hand_middle_4",
                  _IDX["shoulder_l"], _IDX["elbow_l"], _IDX["wrist_l"], _IDX["pinky_l"], _IDX["index_l"])
        set_chain("right_arm", "right_elbow", "right_hand", "right_hand_middle_4",
                  _IDX["shoulder_r"], _IDX["elbow_r"], _IDX["wrist_r"], _IDX["pinky_r"], _IDX["index_r"])

        def set_leg(j_leg, j_knee, j_foot, j_toe, h_i, k_i, a_i, t_i):
            jl, jk, jf, jt = idx[j_leg], idx[j_knee], idx[j_foot], idx[j_toe]
            if ok(h_i, k_i):
                Wt[jl] = _min_rot(rest[jk] - rest[jl], P[k_i] - P[h_i])
            if ok(k_i, a_i):
                Wt[jk] = _min_rot(rest[jf] - rest[jk], P[a_i] - P[k_i])
            if ok(a_i, t_i):
                Wt[jf] = _min_rot(rest[jt] - rest[jf], P[t_i] - P[a_i])

        set_leg("left_leg", "left_knee", "left_foot", "left_toe_base",
                _IDX["hip_l"], _IDX["knee_l"], _IDX["ankle_l"], _IDX["foot_l"])
        set_leg("right_leg", "right_knee", "right_foot", "right_toe_base",
                _IDX["hip_r"], _IDX["knee_r"], _IDX["ankle_r"], _IDX["foot_r"])

        if head_rot is not None:
            Wt[idx["head"]] = np.asarray(head_rot, dtype=np.float64)
        else:
            eyeL, eyeR, nose = _IDX["eye_l"], _IDX["eye_r"], _IDX["nose"]
            if ok(eyeL, eyeR, nose):
                s0 = rest[idx["left_eye"]] - rest[idx["right_eye"]]
                eye_mid0 = (rest[idx["left_eye"]] + rest[idx["right_eye"]]) / 2.0
                f0 = self.model.nose_rest - eye_mid0
                eye_mid_t = (P[eyeL] + P[eyeR]) / 2.0
                Wt[idx["head"]] = _frame_rot(s0, f0, P[eyeL] - P[eyeR], P[nose] - eye_mid_t)

        rots = np.zeros((self._num_joints, 3), dtype=np.float32)
        world: dict[int, np.ndarray] = {}
        for j in range(self._num_joints):
            p = self._parents[j]
            wp = world[p] if p >= 0 else np.eye(3)
            if j in Wt:
                L = wp.T @ Wt[j]
                rv = Rotation.from_matrix(L).as_rotvec()
                rots[j] = (B[j].T @ rv).astype(np.float32)
                world[j] = wp @ L
            else:
                world[j] = wp
        return rots

    # -------------------------------------------------------------- smoothing
    def _smooth_rotations(self, raw: np.ndarray) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        q = Rotation.from_rotvec(raw.astype(np.float64)).as_quat()  # (J,4) xyzw
        if self._prev_q is not None:
            dots = np.sum(q * self._prev_q, axis=1)
            q[dots < 0] *= -1.0
            alpha = self.smooth_alpha
            if alpha > 0:
                q = alpha * self._prev_q + (1.0 - alpha) * q
                norms = np.linalg.norm(q, axis=1, keepdims=True)
                norms[norms < 1e-8] = 1.0
                q = q / norms
        self._prev_q = q
        return Rotation.from_quat(q).as_rotvec().astype(np.float32)

    # ---------------------------------------------------------------- process
    def process(self, frame_bgr, timestamp_ms: float) -> dict:
        """处理一帧 BGR 图像，返回该帧的动作 + 表情结果字典。"""
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return self._on_no_frame()

        import cv2

        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = int(round(float(timestamp_ms)))
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts

        pose_res = self._pose.detect_for_video(mp_image, ts)

        head_rot = None
        blendshapes: dict[str, float] | None = None
        if self._face is not None:
            face_res = self._face.detect_for_video(mp_image, ts)
            mats = getattr(face_res, "facial_transformation_matrixes", None) or []
            if mats:
                head_rot = np.asarray(mats[0], dtype=np.float64)[:3, :3]
            shapes = getattr(face_res, "face_blendshapes", None) or []
            if shapes:
                blendshapes = {str(c.category_name): float(c.score) for c in shapes[0]}

        expression, face_detected = self.expr.update_blendshapes(blendshapes)

        world_landmarks = getattr(pose_res, "pose_world_landmarks", None) or []
        if world_landmarks:
            world = world_landmarks[0]
            pts = np.array([[w.x, -w.y, -w.z] for w in world], dtype=np.float64)
            vis = np.array([w.visibility for w in world], dtype=np.float64)
            raw_rots = self._fit_pose(pts, vis, head_rot=head_rot)
            rots = self._smooth_rotations(raw_rots)
            self._last_rots = rots
            self._has_pose = True
            self._lost_pose = 0
            body_detected = True
        else:
            body_detected = False
            if not self._has_pose and head_rot is not None:
                # 从未检测到人体，但有人脸：只保留头部旋转
                pts = np.zeros((33, 3), dtype=np.float64)
                vis = np.zeros(33, dtype=np.float64)
                raw_rots = self._fit_pose(pts, vis, head_rot=head_rot)
                self._last_rots = self._smooth_rotations(raw_rots)
            elif self._has_pose:
                self._lost_pose += 1
                if self._lost_pose > self.lost_hold_frames:
                    decayed = (self._last_rots * self.lost_decay).astype(np.float32)
                    self._last_rots = decayed
                    if self._prev_q is not None:
                        from scipy.spatial.transform import Rotation

                        self._prev_q = Rotation.from_rotvec(decayed.astype(np.float64)).as_quat()
            rots = self._last_rots

        translation = np.zeros(3, dtype=np.float32)
        return {
            "rotations": rots.astype(np.float32),
            "translation": translation,
            "expression": expression.astype(np.float32),
            "body_detected": bool(body_detected),
            "face_detected": bool(face_detected),
        }

    def _on_no_frame(self) -> dict:
        expression, face_detected = self.expr.update_blendshapes(None)
        return {
            "rotations": self._last_rots.copy(),
            "translation": np.zeros(3, dtype=np.float32),
            "expression": expression.astype(np.float32),
            "body_detected": False,
            "face_detected": bool(face_detected),
        }

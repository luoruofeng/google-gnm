"""表情转换：MediaPipe 52 ARKit blendshape → OPENXR_HEAD 68 维 → GNM 383 维 PCA 系数。

转换后的 383 维系数与 GNM HEAD / BODY 的表情 PCA 基一致，可直接写入 BODY 的
形态键（shape keys）。平滑、增益与丢脸衰减都在 OPENXR 空间完成。
"""

from __future__ import annotations

import numpy as np

from .model import BodyModel

# MediaPipe Face Landmarker 输出的 52 个 blendshape 名称（顺序固定）
ARKIT_BLENDSHAPES: tuple[str, ...] = (
    "_neutral",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
)

# 与 gnm/shape/demos/gnm_realtime_demo.py 一致的 ARKit → OPENXR 映射
MP_TO_OPENXR: dict[str, tuple[tuple[str, float], ...]] = {
    "browDownLeft": (("brow_lowerer_l", 1.0),),
    "browDownRight": (("brow_lowerer_r", 1.0),),
    "browInnerUp": (("inner_brow_raiser_l", 1.0), ("inner_brow_raiser_r", 1.0)),
    "browOuterUpLeft": (("outer_brow_raiser_l", 1.0),),
    "browOuterUpRight": (("outer_brow_raiser_r", 1.0),),
    "cheekPuff": (("cheek_puff_l", 1.0), ("cheek_puff_r", 1.0)),
    "cheekSquintLeft": (("cheek_raiser_l", 1.0),),
    "cheekSquintRight": (("cheek_raiser_r", 1.0),),
    "eyeBlinkLeft": (("eyes_closed_l", 1.0),),
    "eyeBlinkRight": (("eyes_closed_r", 1.0),),
    "eyeSquintLeft": (("lid_tightener_l", 1.0),),
    "eyeSquintRight": (("lid_tightener_r", 1.0),),
    "eyeWideLeft": (("upper_lid_raiser_l", 1.0),),
    "eyeWideRight": (("upper_lid_raiser_r", 1.0),),
    "jawForward": (("jaw_thrust", 1.0),),
    "jawLeft": (("jaw_sideways_left", 1.0),),
    "jawRight": (("jaw_sideways_right", 1.0),),
    "jawOpen": (("jaw_drop", 1.0),),
    "mouthClose": (("lips_toward", 0.8),),
    "mouthDimpleLeft": (("dimpler_l", 1.0),),
    "mouthDimpleRight": (("dimpler_r", 1.0),),
    "mouthFrownLeft": (("lip_corner_depressor_l", 1.0),),
    "mouthFrownRight": (("lip_corner_depressor_r", 1.0),),
    "mouthFunnel": (
        ("lip_funneler_lb", 1.0),
        ("lip_funneler_lt", 1.0),
        ("lip_funneler_rb", 1.0),
        ("lip_funneler_rt", 1.0),
    ),
    "mouthLeft": (("mouth_left", 1.0),),
    "mouthRight": (("mouth_right", 1.0),),
    "mouthLowerDownLeft": (("lower_lip_depressor_l", 1.0),),
    "mouthLowerDownRight": (("lower_lip_depressor_r", 1.0),),
    "mouthPressLeft": (("lip_pressor_l", 1.0),),
    "mouthPressRight": (("lip_pressor_r", 1.0),),
    "mouthPucker": (("lip_pucker_l", 1.0), ("lip_pucker_r", 1.0)),
    "mouthRollLower": (("lip_suck_lb", 1.0), ("lip_suck_rb", 1.0)),
    "mouthRollUpper": (("lip_suck_lt", 1.0), ("lip_suck_rt", 1.0)),
    "mouthShrugLower": (("chin_raiser_b", 1.0),),
    "mouthShrugUpper": (("chin_raiser_t", 1.0),),
    "mouthSmileLeft": (("lip_corner_puller_l", 1.0),),
    "mouthSmileRight": (("lip_corner_puller_r", 1.0),),
    "mouthStretchLeft": (("lip_stretcher_l", 1.0),),
    "mouthStretchRight": (("lip_stretcher_r", 1.0),),
    "mouthUpperUpLeft": (("upper_lip_raiser_l", 1.0),),
    "mouthUpperUpRight": (("upper_lip_raiser_r", 1.0),),
    "noseSneerLeft": (("nose_wrinkler_l", 1.0),),
    "noseSneerRight": (("nose_wrinkler_r", 1.0),),
    # eyeLook* 被忽略：OPENXR_HEAD 没有注视方向的表情形变
}


class ExpressionPipeline:
    """单帧 blendshape → 383 维 PCA 系数，带平滑、增益与丢脸衰减。"""

    def __init__(self, model: BodyModel, ecfg) -> None:
        self.model = model
        self.expression_dim = model.expression_dim
        self.openxr_dim = len(model.openxr_names)
        self.smooth_alpha = float(ecfg.get("smooth_alpha", 0.5) or 0.0)
        self.smooth_alpha = max(0.0, min(0.95, self.smooth_alpha))
        gain_val = ecfg.get("gain", 1.0)
        self.gain = float(1.0 if gain_val is None else gain_val)
        decay_val = ecfg.get("lost_decay", 0.85)
        self.lost_decay = float(0.85 if decay_val is None else decay_val)
        self.lost_decay = max(0.0, min(1.0, self.lost_decay))
        self.lost_hold_frames = int(ecfg.get("lost_hold_frames", 2) or 0)
        # 预计算映射：arkit 名称 → [(openxr 索引, 权重)]
        self._mapping: list[tuple[str, tuple[tuple[int, float], ...]]] = []
        for mp_name, targets in MP_TO_OPENXR.items():
            idx_targets = tuple(
                (model.openxr_index[name], gain) for name, gain in targets
                if name in model.openxr_index
            )
            if idx_targets:
                self._mapping.append((mp_name, idx_targets))

        self._openxr = np.zeros(self.openxr_dim, dtype=np.float32)
        self._seen = False
        self._lost = 0

    def reset(self) -> None:
        self._openxr[:] = 0.0
        self._seen = False
        self._lost = 0

    def _smooth(self, target: np.ndarray) -> np.ndarray:
        alpha = self.smooth_alpha
        if alpha > 0 and self._seen:
            return (alpha * self._openxr + (1.0 - alpha) * target).astype(np.float32)
        return target

    def update_blendshapes(self, scores: dict[str, float] | None) -> tuple[np.ndarray, bool]:
        """输入 52 个 blendshape 分数的字典（或 None 表示未检测到人脸），返回 (383 系数, detected)。"""
        if not scores:
            self._lost += 1
            factor = 1.0 if (not self._seen or self._lost <= self.lost_hold_frames) else self.lost_decay
            if self._seen and factor < 1.0:
                self._openxr = (self._openxr * factor).astype(np.float32)
            return self.model.openxr_to_pca(self._openxr), False
        self._lost = 0
        target = np.zeros(self.openxr_dim, dtype=np.float32)
        for mp_name, targets in self._mapping:
            score = float(scores.get(mp_name, 0.0)) * self.gain
            if score <= 1e-5:
                continue
            for idx, gain in targets:
                target[idx] += gain * score
        np.clip(target, 0.0, 1.5, out=target)
        self._openxr = self._smooth(target)
        self._seen = True
        return self.model.openxr_to_pca(self._openxr), True

    def update_scores_vector(self, values: np.ndarray | None) -> tuple[np.ndarray, bool]:
        """输入按 ARKIT_BLENDSHAPES 顺序排列的 52 维向量。"""
        if values is None:
            return self.update_blendshapes(None)
        arr = np.asarray(values, dtype=np.float32)
        n = min(arr.shape[-1], len(ARKIT_BLENDSHAPES))
        scores = {ARKIT_BLENDSHAPES[i]: float(arr[i]) for i in range(n)}
        return self.update_blendshapes(scores)

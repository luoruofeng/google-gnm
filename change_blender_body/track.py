"""动作 + 表情轨道数据结构与 JSON 序列化。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class BodyMotionTrack:
    """一条 GNM 全身动作/表情轨道（逐帧）。"""

    fps: float
    joint_names: list[str]
    joint_parents: list[int]
    expression_names: list[str]
    frames: list[dict] = field(default_factory=list)
    source: str = ""

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    @property
    def num_body_detected(self) -> int:
        return sum(1 for f in self.frames if f.get("body_detected"))

    @property
    def num_face_detected(self) -> int:
        return sum(1 for f in self.frames if f.get("face_detected"))

    def append(self, result: dict) -> None:
        self.frames.append(
            {
                "rotations": np.asarray(result["rotations"], dtype=np.float32).reshape(-1, 3).tolist(),
                "translation": np.asarray(result["translation"], dtype=np.float32).reshape(3).tolist(),
                "expression": np.asarray(result["expression"], dtype=np.float32).reshape(-1).tolist(),
                "body_detected": bool(result.get("body_detected", False)),
                "face_detected": bool(result.get("face_detected", False)),
            }
        )

    def rotations_array(self) -> np.ndarray:
        """返回 (F, J, 3) 旋转向量数组（空轨道时 shape (0, J, 3)）。"""
        if not self.frames:
            return np.zeros((0, len(self.joint_names), 3), dtype=np.float32)
        return np.asarray([f["rotations"] for f in self.frames], dtype=np.float32)

    def expressions_array(self) -> np.ndarray:
        if not self.frames:
            return np.zeros((0, len(self.expression_names)), dtype=np.float32)
        return np.asarray([f["expression"] for f in self.frames], dtype=np.float32)

    def to_dict(self) -> dict:
        return {
            "format": "gnm_body_motion_track",
            "fps": float(self.fps),
            "joint_names": list(self.joint_names),
            "joint_parents": [int(p) for p in self.joint_parents],
            "expression_names": list(self.expression_names),
            "frames": self.frames,
            "source": self.source,
        }

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)
        return p

"""GNM V4 BODY 模型资源：骨架参数、网格、表情基与 OPENXR→PCA 表情转换。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# 头部表情转换：MediaPipe(ARKit) → OPENXR_HEAD → HEAD 的 383 维 PCA。
# BODY 与 HEAD 的 expression_names 相同，因此同一组 PCA 系数可直接驱动 BODY 表情基。
CONVERSION_LAMBDA = 1e-4


class BodyModel:
    """封装 GNM BODY 模型及其驱动 Blender 所需的全部静态数据。"""

    def __init__(self) -> None:
        from gnm.shape import gnm_numpy as g
        from gnm.shape.conversion.openxr.openxr_to_pca.openxr_to_pca_converter import OpenXRToPCAConverter

        self.body = g.GNM.from_remote(version=g.GNMMajorVersion.V4, variant=g.GNMVariant.BODY)
        self.head = g.GNM.from_remote(version=g.GNMMajorVersion.V4, variant=g.GNMVariant.HEAD)
        self.openxr = g.GNM.from_remote(version=g.GNMMajorVersion.V4, variant=g.GNMVariant.OPENXR_HEAD)

        m = self.body
        self.joint_names: list[str] = list(m.joint_names)
        self.num_joints: int = int(m.num_joints)
        self.joint_index: dict[str, int] = {n: i for i, n in enumerate(self.joint_names)}
        self.parents: list[int] = [int(p) for p in m.joint_parent_indices]
        self.rest: np.ndarray = np.asarray(m.template_joint_positions, dtype=np.float64)
        self.bone_orientations: np.ndarray = np.asarray(
            m.bone_aligned_template_joint_orientations, dtype=np.float64
        )
        self.identity_dim: int = int(m.identity_dim)
        self.identity_zero: np.ndarray = np.zeros(self.identity_dim, dtype=np.float32)

        self.template_vertices: np.ndarray = np.asarray(m.template_vertex_positions, dtype=np.float32)
        self.triangles: np.ndarray = np.asarray(m.triangles, dtype=np.int32)
        self.skinning_weights: np.ndarray = np.asarray(m.skinning_weights, dtype=np.float32)

        self.expression_names: list[str] = list(m.expression_names)
        self.expression_dim: int = int(m.expression_dim)
        self.expression_basis: np.ndarray = np.asarray(m.expression_basis, dtype=np.float32)

        # 头部鼻尖静止位置（head 顶点组中 z 最大者）
        head_verts = self.template_vertices[m.vertex_group_indices("head")]
        self.nose_rest: np.ndarray = head_verts[int(np.argmax(head_verts[:, 2]))].astype(np.float64)

        # OPENXR_HEAD 68 维参数 ↔ HEAD PCA 383 维转换
        self.openxr_names: list[str] = list(self.openxr.expression_names)
        self.openxr_index: dict[str, int] = {n: i for i, n in enumerate(self.openxr_names)}
        self.openxr_dim: int = len(self.openxr_names)
        self._converter = OpenXRToPCAConverter(
            pca_gnm=self.head, openxr_gnm=self.openxr, lambda_=CONVERSION_LAMBDA
        )

    def openxr_to_pca(self, openxr_values: np.ndarray) -> np.ndarray:
        """OPENXR 68 维参数（shape (..., 68)）→ HEAD/BODY 的 383 维 PCA 系数。"""
        arr = np.asarray(openxr_values, dtype=np.float32)
        out = np.asarray(self._converter(arr), dtype=np.float32)
        return out.reshape(arr.shape[:-1] + (self.expression_dim,))

    def select_expression_indices(
        self, coefficients: np.ndarray, max_keys: int
    ) -> list[int]:
        """按轨道中的最大顶点位移挑选最活跃的 shape key 索引。"""
        coef = np.asarray(coefficients, dtype=np.float32)  # (F, E)
        if coef.size == 0:
            return []
        activity = np.abs(coef).max(axis=0)  # (E,)
        basis_scale = np.sqrt((self.expression_basis ** 2).sum(axis=(1, 2)))  # (E,)
        score = activity * basis_scale
        order = np.argsort(-score)
        picked = [int(i) for i in order if score[i] > 1e-6]
        return picked[: max(1, int(max_keys))]

    def export_blend_data(
        self, path: str | Path, expression_indices: list[int]
    ) -> Path:
        """导出 Blender 端脚本所需数据（网格、权重、骨架、选中表情基）。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        idx = np.asarray(expression_indices, dtype=np.int64)
        expr_basis = self.expression_basis[idx] if idx.size else np.zeros((0, 0, 3), dtype=np.float32)
        expr_names = np.asarray([self.expression_names[int(i)] for i in idx], dtype=str)
        np.savez(
            p,
            template_vertices=self.template_vertices.astype(np.float32),
            triangles=self.triangles.astype(np.int32),
            skinning_weights=self.skinning_weights.astype(np.float32),
            joint_names=np.asarray(self.joint_names, dtype=str),
            joint_parents=np.asarray(self.parents, dtype=np.int32),
            rest_joints=self.rest.astype(np.float32),
            bone_orientations=self.bone_orientations.astype(np.float32),
            expression_basis=expr_basis.astype(np.float32),
            expression_names=expr_names,
            expression_indices=idx.astype(np.int32),
        )
        return p

    def evaluate_rest_lbs(
        self,
        rotations: np.ndarray,
        expression: np.ndarray,
        translation: np.ndarray | None = None,
    ) -> np.ndarray:
        """仅用于数值验证：按 GNM 控制关节 LBS 计算顶点位置。"""
        rot = np.asarray(rotations, dtype=np.float32)
        expr = np.asarray(expression, dtype=np.float32)
        trans = np.zeros(3, dtype=np.float32) if translation is None else np.asarray(translation, dtype=np.float32)
        tr = np.asarray(
            self.body.get_posed_joint_transforms(self.identity_zero, rot, trans), dtype=np.float64
        )
        # D_j = T_j @ B_j^T @ Trans(-rest_j)
        D = np.zeros((self.num_joints, 4, 4), dtype=np.float64)
        B = self.bone_orientations
        for j in range(self.num_joints):
            D[j, :3, :3] = tr[j, :3, :3] @ B[j].T
            D[j, :3, 3] = tr[j, :3, 3] - D[j, :3, :3] @ self.rest[j]
            D[j, 3, 3] = 1.0
        verts = self.template_vertices.astype(np.float64) + np.einsum(
            "e,evc->vc", expr, self.expression_basis.astype(np.float64)
        )
        hom = np.concatenate([verts, np.ones((verts.shape[0], 1))], axis=1)  # (V,4)
        w = self.skinning_weights.astype(np.float64)  # (J,V)
        out = np.zeros((verts.shape[0], 3), dtype=np.float64)
        for j in range(self.num_joints):
            active = w[j] > 1e-8
            if not np.any(active):
                continue
            deformed = hom[active] @ D[j].T
            out[active] += w[j, active, None] * deformed[:, :3]
        return out

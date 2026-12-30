"""人脸对齐工具：ArcFace 5 点模板、相似变换估计、归一化裁剪。"""

from __future__ import annotations

import cv2
import numpy as np

# ArcFace 112x112 标准 5 点模板（左眼、右眼、鼻尖、左嘴角、右嘴角）
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def template_for(size: int) -> np.ndarray:
    """返回指定尺寸下的对齐模板（与 insightface norm_crop2 保持一致）。

    与 insightface 一致：112 模板直接按 ratio 缩放；非 112 整数倍（如 inswapper 的 128）
    使用 ratio=size/128、并整体向右平移 8*ratio，否则人脸在 128 画布中会偏左 8 像素，
    导致 inswapper 输入分布对不上、换脸效果明显变弱。
    """
    if size % 112 == 0:
        ratio = float(size) / 112.0
        diff_x = 0.0
    else:
        ratio = float(size) / 128.0
        diff_x = 8.0 * ratio
    dst = ARCFACE_TEMPLATE * ratio
    dst[:, 0] += diff_x
    return dst


def estimate_affine(kps: np.ndarray, size: int) -> np.ndarray:
    """由 5 关键点估计到模板的相似变换矩阵 (2x3)。"""
    kps = np.asarray(kps, dtype=np.float32).reshape(5, 2)
    dst = template_for(size)
    matrix, _ = cv2.estimateAffinePartial2D(kps, dst, method=cv2.LMEDS)
    if matrix is None:
        matrix, _ = cv2.estimateAffinePartial2D(kps, dst, method=cv2.RANSAC)
    if matrix is None:
        raise RuntimeError("无法估计人脸对齐矩阵")
    return matrix.astype(np.float32)


def norm_crop(img: np.ndarray, kps: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """按 5 关键点对齐裁剪为 size x size，返回 (裁剪图, 变换矩阵)。"""
    matrix = estimate_affine(kps, size)
    crop = cv2.warpAffine(img, matrix, (size, size), borderValue=0.0)
    return crop, matrix

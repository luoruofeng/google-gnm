"""换脸相关模型：ArcFace 身份特征提取、inswapper 换脸与贴回融合。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .face_align import norm_crop


class FaceRecognizer:
    """ArcFace (w600k_r50.onnx)：输出 512 维归一化身份特征。"""

    def __init__(self, session, input_size=(112, 112), input_mean=127.5, input_std=127.5):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.input_size = tuple(input_size)
        self.input_mean = float(input_mean)
        self.input_std = float(input_std)

    def embed(self, img_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        crop, _ = norm_crop(img_bgr, kps, self.input_size[0])
        blob = cv2.dnn.blobFromImage(
            crop, 1.0 / self.input_std, self.input_size, (self.input_mean,) * 3, swapRB=True
        )
        feat = self.session.run(None, {self.input_name: blob})[0].reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(feat))
        if norm > 0:
            feat /= norm
        return feat


def _build_mask(size: int, scale: float, blur: float) -> np.ndarray:
    """在对齐后的 size x size 空间里生成面部椭圆蒙版（0~1）。

    对齐模板中 5 个关键点覆盖眉毛~下巴、两颊之间；椭圆以两颊中点为中心，
    默认 scale=1.1 时能完整覆盖整张脸（含眉毛、脸颊、下巴）；默认 blur=0 为硬边，
    避免羽化过渡把原脸和新脸半透明混合、在脸周围形成一圈发虚的模糊带。
    """
    mask = np.zeros((size, size), dtype=np.float32)
    center = (int(round(size * 0.50)), int(round(size * 0.60)))
    axes = (max(1, int(round(size * 0.36 * scale))), max(1, int(round(size * 0.44 * scale))))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
    sigma = max(float(blur) / 2.0, 0.1)
    if float(blur) > 0 and sigma > 0.1:
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
    mask = np.clip(mask, 0.0, 1.0)
    # 椭圆可能延伸到 128 对齐图的下边缘（下巴位置），而对齐图边界外是黑色/模型的 padding，
    # 贴回时会在下巴下方留下一条黑色细横线；这里让蒙版在裁剪框四边衰减到 0，彻底去掉边界黑线。
    # 衰减带尽量窄，避免在下巴/颈部产生一圈半透明过渡（看起来发虚/模糊）。
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dist = np.minimum(np.minimum(xx, size - 1 - xx), np.minimum(yy, size - 1 - yy))
    border = max(2.0, size * 0.03)
    edge = np.clip(dist / border, 0.0, 1.0)
    edge = edge * edge * (3.0 - 2.0 * edge)
    return mask * edge


def _match_color(fake_bgr: np.ndarray, orig_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    sel = mask > 0.5
    if not np.any(sel):
        return fake_bgr
    out = fake_bgr.astype(np.float32)
    orig = orig_bgr.astype(np.float32)
    for c in range(3):
        fc = out[..., c][sel]
        oc = orig[..., c][sel]
        f_std = float(fc.std()) + 1e-6
        o_std = float(oc.std()) + 1e-6
        out[..., c] = (out[..., c] - fc.mean()) * (o_std / f_std) + oc.mean()
    return np.clip(out, 0, 255).astype(np.uint8)


class FaceSwapper:
    """inswapper_128.onnx 换脸模型封装。"""

    VALID_RANGES = ("auto", "minus_one_to_one", "zero_to_one", "zero_to_255")

    def __init__(
        self,
        session,
        model_path: str | Path,
        align_size: int = 128,
        input_mean: float = 0.0,
        input_std: float = 255.0,
    ):
        self.session = session
        self.align_size = int(align_size)
        self.input_mean = float(input_mean)
        self.input_std = float(input_std)
        inputs = session.get_inputs()
        target = [i for i in inputs if len(i.shape) == 4]
        source = [i for i in inputs if len(i.shape) == 2]
        if not target or not source:
            raise RuntimeError(f"无法识别 inswapper 模型输入：{[i.name for i in inputs]}")
        self.target_input = target[0].name
        self.source_input = source[0].name
        self.emap = self._load_emap(model_path)
        self._mask_cache: dict[tuple, np.ndarray] = {}

    @staticmethod
    def _load_emap(model_path: str | Path) -> np.ndarray:
        from onnx import numpy_helper
        import onnx

        model = onnx.load(str(model_path), load_external_data=False)
        inits = model.graph.initializer
        if not inits:
            raise RuntimeError("inswapper 模型中没有找到 initializer（emap）")
        chosen = None
        for init in inits:
            if init.name.lower() == "emap":
                chosen = init
                break
        if chosen is None:
            chosen = inits[-1]
        emap = np.asarray(numpy_helper.to_array(chosen), dtype=np.float32)
        if emap.ndim != 2 or 512 not in emap.shape:
            raise RuntimeError(f"emap 形状异常：{emap.shape}")
        if emap.shape[0] != 512:
            emap = emap.T
        return np.ascontiguousarray(emap)

    def latent_from_embedding(self, normed_embedding: np.ndarray) -> np.ndarray:
        latent = np.dot(normed_embedding.reshape(1, -1).astype(np.float32), self.emap)
        norm = float(np.linalg.norm(latent))
        if norm > 0:
            latent /= norm
        return latent.astype(np.float32)

    def _to_bgr(self, pred: np.ndarray, output_range: str) -> np.ndarray:
        arr = pred[0].transpose(1, 2, 0).astype(np.float32)
        rng = output_range
        if rng == "auto":
            vmin, vmax = float(arr.min()), float(arr.max())
            if vmin < -0.05:
                rng = "minus_one_to_one"
            elif vmax <= 1.5:
                rng = "zero_to_one"
            else:
                rng = "zero_to_255"
        if rng == "minus_one_to_one":
            arr = arr * 127.5 + 127.5
        elif rng == "zero_to_one":
            arr = arr * 255.0
        arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    def swap_aligned(self, aimg_bgr: np.ndarray, latent: np.ndarray, output_range: str = "auto") -> np.ndarray:
        size = (self.align_size, self.align_size)
        blob = cv2.dnn.blobFromImage(
            aimg_bgr, 1.0 / self.input_std, size, (self.input_mean,) * 3, swapRB=True
        )
        pred = self.session.run(None, {self.target_input: blob, self.source_input: latent})[0]
        return self._to_bgr(pred, output_range)

    def apply(
        self,
        frame_bgr: np.ndarray,
        kps: np.ndarray,
        latent: np.ndarray,
        *,
        mask_scale: float = 1.1,
        mask_blur: float = 0.0,
        color_match: str = "mean_std",
        output_range: str = "auto",
        sharpen: float = 0.0,
    ) -> np.ndarray:
        """把目标脸换成源身份，返回新的 BGR 帧。"""
        aimg, matrix = norm_crop(frame_bgr, kps, self.align_size)
        fake_bgr = self.swap_aligned(aimg, latent, output_range)
        if float(sharpen) > 0:
            # 128 分辨率输出放大回原帧会偏软，用轻度 USM 提升五官清晰度
            blurred = cv2.GaussianBlur(fake_bgr, (0, 0), 1.0)
            fake_bgr = cv2.addWeighted(fake_bgr, 1.0 + float(sharpen), blurred, -float(sharpen), 0)

        key = (self.align_size, round(float(mask_scale), 3), round(float(mask_blur), 2))
        mask = self._mask_cache.get(key)
        if mask is None:
            mask = _build_mask(self.align_size, float(mask_scale), float(mask_blur))
            self._mask_cache[key] = mask

        if str(color_match).lower() == "mean_std":
            fake_bgr = _match_color(fake_bgr, aimg, mask)

        h, w = frame_bgr.shape[:2]
        inv = cv2.invertAffineTransform(matrix)
        warped_fake = cv2.warpAffine(fake_bgr, inv, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        warped_mask = cv2.warpAffine(mask, inv, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        alpha = np.clip(warped_mask, 0.0, 1.0)[..., None]
        blended = frame_bgr.astype(np.float32) * (1.0 - alpha) + warped_fake.astype(np.float32) * alpha
        return np.clip(blended, 0.0, 255.0).astype(np.uint8)

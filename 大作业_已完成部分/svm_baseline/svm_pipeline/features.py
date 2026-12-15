"""RGBIR 逐像素手工特征。

GLCM 使用全图坐标锚定的非重叠 32×32 纹理单元，而不是逐像素滑窗。
每个单元分别计算水平和垂直、距离为 1 的对称归一化共生矩阵，
计算属性后取两个方向的算术平均，再把属性广播回单元内像素。
这保留真实 GLCM 定义，并降低大幅遥感影像上的重复计算成本；
其空间分辨率低于光谱和邻域特征，应在实验报告中明确说明。
"""

from typing import List, Tuple

import numpy as np
from scipy.ndimage import uniform_filter


FEATURE_SETS = ["SVM-1", "SVM-2", "SVM-3", "SVM-4"]
_SPECTRAL_NAMES = ["R", "G", "B", "NIR"]
_INDEX_NAMES = ["NDVI", "NDWI"]
_NEIGHBOR_NAMES = [
    "{}_{}x{}_{}".format(band, size, size, statistic)
    for size in (3, 5)
    for statistic in ("mean", "std")
    for band in _SPECTRAL_NAMES
]
_GLCM_NAMES = ["GLCM_contrast", "GLCM_homogeneity", "GLCM_energy", "GLCM_correlation"]
_ALL_NAMES = _SPECTRAL_NAMES + _INDEX_NAMES + _NEIGHBOR_NAMES + _GLCM_NAMES
_DIMS = {"SVM-1": 4, "SVM-2": 6, "SVM-3": 22, "SVM-4": 26}


def feature_names(feature_set: str = "SVM-4", multiscale=False) -> List[str]:
    """返回稳定的列顺序，方便其他模型和组员核对实验配置。"""
    if feature_set not in _DIMS:
        raise ValueError("Unknown feature set: {!r}".format(feature_set))
    names = list(_ALL_NAMES[:_DIMS[feature_set]])
    if multiscale and feature_set in ("SVM-3", "SVM-4"):
        names[22:22] = [f"{band}_{size}x{size}_{stat}"
                        for size in (15, 31, 61) for stat in ("mean", "std")
                        for band in ("luminance", "NIR", "NDVI")]
    return names


def feature_indices(feature_set: str = "SVM-4") -> List[int]:
    """从一次提取的 SVM-4 特征中选择某一组的列。"""
    return list(range(len(feature_names(feature_set))))


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.zeros_like(numerator, dtype=np.float32)
    np.divide(numerator, denominator, out=result, where=np.abs(denominator) > 1e-8)
    return result


def _glcm_properties(counts: np.ndarray, levels: int) -> np.ndarray:
    """每行一个单元的共生矩阵，返回四个 Haralick/GLCM 属性。"""
    matrix = counts.reshape(-1, levels, levels).astype(np.float64)
    matrix += np.swapaxes(matrix, 1, 2).copy()
    total = matrix.sum(axis=(1, 2), keepdims=True)
    # 无像素对的极小边界单元按唯一灰度 0 的退化分布处理。
    empty = total[:, 0, 0] == 0
    matrix[empty, 0, 0] = 1
    total[empty] = 1
    matrix /= total
    values = np.arange(levels, dtype=np.float64)
    delta_squared = (values[:, None] - values[None, :]) ** 2
    contrast = np.sum(matrix * delta_squared, axis=(1, 2))
    homogeneity = np.sum(matrix / (1.0 + delta_squared), axis=(1, 2))
    energy = np.sqrt(np.sum(matrix * matrix, axis=(1, 2)))
    px = matrix.sum(axis=2)
    py = matrix.sum(axis=1)
    mux = (px * values).sum(axis=1)
    muy = (py * values).sum(axis=1)
    stdx = np.sqrt(np.maximum((px * values ** 2).sum(axis=1) - mux ** 2, 0))
    stdy = np.sqrt(np.maximum((py * values ** 2).sum(axis=1) - muy ** 2, 0))
    covariance = (
        matrix * (values[None, :, None] - mux[:, None, None])
        * (values[None, None, :] - muy[:, None, None])
    ).sum(axis=(1, 2))
    denominator = stdx * stdy
    # 与常用 graycoprops 约定一致：零方差时 correlation=1。
    correlation = np.ones_like(covariance)
    np.divide(covariance, denominator, out=correlation, where=denominator > 1e-12)
    return np.stack((contrast, homogeneity, energy, correlation), axis=-1).astype(np.float32)


def _glcm_grid(rgb: np.ndarray, cell: int, levels: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    gray = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    quantized = np.minimum((gray * (levels / 256.0)).astype(np.int32), levels - 1)
    nr, nc = (h + cell - 1) // cell, (w + cell - 1) // cell
    unit_ids = (np.arange(h)[:, None] // cell) * nc + np.arange(w)[None, :] // cell
    props = []
    # 在每个方向上一次 bincount 聚合所有单元，避免对每个像素反复建矩阵。
    for axis in (1, 0):
        if axis == 1:
            keep = (np.arange(max(0, w - 1)) + 1) % cell != 0
            a, b = quantized[:, :-1][:, keep], quantized[:, 1:][:, keep]
            ids = unit_ids[:, :-1][:, keep]
        else:
            keep = (np.arange(max(0, h - 1)) + 1) % cell != 0
            a, b = quantized[:-1, :][keep, :], quantized[1:, :][keep, :]
            ids = unit_ids[:-1, :][keep, :]
        flat = ids * (levels * levels) + a * levels + b
        counts = np.bincount(flat.ravel(), minlength=nr * nc * levels * levels)
        props.append(_glcm_properties(counts.reshape(nr * nc, -1), levels))
    grid = ((props[0] + props[1]) * np.float32(0.5)).reshape(nr, nc, 4)
    return np.repeat(np.repeat(grid, cell, axis=0), cell, axis=1)[:h, :w]


def extract_features(
    image: np.ndarray,
    feature_set: str = "SVM-4",
    origin: Tuple[int, int] = (0, 0),
    glcm_cell: int = 32,
    glcm_levels: int = 16,
    multiscale: bool = False,
) -> np.ndarray:
    """提取 H×W×D float32 特征，输入波段顺序严格为 R,G,B,NIR。

    输入通常为 uint8；浮点输入也按原始 DN 0..255 处理。非有限值置零，
    有效像素掩膜必须由调用方维护，在训练/评价时排除 NoData。
    读取分块时，origin 必须锚定 GLCM 网格；读取至少一个单元 halo 后
    裁掉 halo，可让中心像素的特征与整图提取保持一致。
    """
    feature_names(feature_set)  # 尽早校验配置，避免静默使用错误特征组。
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 4 or min(image.shape[:2]) < 1:
        raise ValueError("Expected nonempty H x W x 4 RGBIR image")
    if glcm_cell < 2 or not 2 <= glcm_levels <= 256:
        raise ValueError("GLCM cell must be >=2 and levels must be in [2,256]")
    if feature_set == "SVM-4" and any(int(v) < 0 or int(v) % glcm_cell for v in origin):
        raise ValueError("GLCM block origin must be nonnegative and aligned to glcm_cell")
    dn = np.nan_to_num(image.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
    np.clip(dn, 0, 255, out=dn)
    spectral = dn / np.float32(255.0)
    if feature_set == "SVM-1":
        return spectral
    red, green, nir = spectral[..., 0], spectral[..., 1], spectral[..., 3]
    ndvi = _safe_ratio(nir - red, nir + red)
    ndwi = _safe_ratio(green - nir, green + nir)
    components = [spectral, np.stack((ndvi, ndwi), axis=-1)]
    if feature_set in ("SVM-3", "SVM-4"):
        for size in (3, 5):
            mean = uniform_filter(spectral, size=(size, size, 1), mode="reflect")
            square_mean = uniform_filter(spectral * spectral, size=(size, size, 1), mode="reflect")
            std = np.sqrt(np.maximum(square_mean - mean * mean, 0))
            components.extend((mean, std))
        if multiscale:
            luminance = 0.299 * red + 0.587 * green + 0.114 * spectral[..., 2]
            channels = np.stack((luminance, nir, ndvi), axis=-1)
            squared = channels * channels
            for size in (15, 31, 61):
                mean = uniform_filter(channels, size=(size, size, 1), mode="reflect")
                second = uniform_filter(squared, size=(size, size, 1), mode="reflect")
                components.extend((mean, np.sqrt(np.maximum(second - mean * mean, 0))))
    if feature_set == "SVM-4":
        components.append(_glcm_grid(dn[..., :3], glcm_cell, glcm_levels))
    return np.concatenate(components, axis=-1).astype(np.float32, copy=False)

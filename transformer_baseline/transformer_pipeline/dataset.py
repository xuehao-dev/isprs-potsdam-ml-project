"""Transformer 基线独立数据流水线（与 SVM 逐像素手工特征流水线完全独立）。

特点：
1. 输入输出格式：图像块张量 (B, 4, H, W) float32（波段顺序严格 R, G, B, NIR）
   与像素级语义掩膜 (B, H, W) int64（类别 0..5，忽略值 255）。
2. 归一化参数仅在 26 景训练集上统计（零验证/测试泄漏）。
3. 训练采样采用分批驻留内存的随机裁剪策略（每轮随机将 26 景分成若干组，每组 6 景
   同时读入内存并在组内混合采样 512×512 随机块），既无需占用数 GB 磁盘切片缓存，
   又保证每个 mini-batch 来自多幅不同影像并覆盖全图任意随机坐标。
4. 遥感数据增强：随机水平/垂直翻转、随机 90° 旋转、轻微亮度/对比度抖动、高斯噪声。
"""

from typing import Dict, Iterator, List, Tuple

import numpy as np
import tifffile
import torch


def normalize_rgbir(patch_uint8: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """将 (H, W, 4) uint8 影像按训练集统计均值/标准差标准化，返回 (4, H, W) float32。"""
    x = patch_uint8.astype(np.float32) / 255.0
    x = (x - mean[None, None, :]) / std[None, None, :]
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def augment_patch(
    image: np.ndarray,
    label: np.ndarray,
    rng: np.random.Generator,
    aug_cfg: Dict,
) -> Tuple[np.ndarray, np.ndarray]:
    """面向高分辨率四通道遥感影像的几何与辐射数据增强。

    参数：
        image: (H, W, 4) float32, 范围 [0, 1]
        label: (H, W) uint8, 取值 0..5 或 255
    """
    if rng.random() < aug_cfg.get("hflip_prob", 0.5):
        image = image[:, ::-1, :]
        label = label[:, ::-1]
    if rng.random() < aug_cfg.get("vflip_prob", 0.5):
        image = image[::-1, :, :]
        label = label[::-1, :]
    if rng.random() < aug_cfg.get("rot90_prob", 0.5):
        k = int(rng.integers(1, 4))
        image = np.rot90(image, k, axes=(0, 1))
        label = np.rot90(label, k, axes=(0, 1))

    # 轻度辐射扰动（保持四波段物理一致性）
    b_jit = float(aug_cfg.get("brightness_jitter", 0.15))
    c_jit = float(aug_cfg.get("contrast_jitter", 0.15))
    if b_jit > 0 or c_jit > 0:
        alpha = np.float32(rng.uniform(1.0 - c_jit, 1.0 + c_jit))
        beta = np.float32(rng.uniform(-b_jit, b_jit))
        image = np.clip(image * alpha + beta, np.float32(0.0), np.float32(1.0))

    if rng.random() < aug_cfg.get("gaussian_noise_prob", 0.25):
        noise_std = np.float32(aug_cfg.get("gaussian_noise_std", 0.02))
        noise = rng.standard_normal(size=image.shape, dtype=np.float32) * noise_std
        image = np.clip(image + noise, np.float32(0.0), np.float32(1.0))

    return np.ascontiguousarray(image), np.ascontiguousarray(label)


def compute_grid_positions(length: int, crop_size: int, stride: int) -> List[int]:
    """生成覆盖 [0, length) 全部像素的滑窗起始坐标（末尾窗口自动贴边对齐）。"""
    if length <= crop_size:
        return [0]
    positions = list(range(0, length - crop_size + 1, stride))
    if positions[-1] != length - crop_size:
        positions.append(length - crop_size)
    return positions


def make_blend_window(crop_size: int) -> np.ndarray:
    """生成 2D 余弦（Hann）平滑加权窗，缓解重叠滑窗拼接边界效应（边缘权重 >= 0.1 避免除零）。"""
    ramp = np.hanning(crop_size).astype(np.float32)
    ramp = 0.1 + 0.9 * ramp
    window = np.outer(ramp, ramp).astype(np.float32)
    return window


class BufferedTileTrainLoader:
    """内存友好的分块驻留随机裁剪训练加载器（无需磁盘预切片缓存）。"""

    def __init__(
        self,
        tile_ids: List[str],
        tile_paths: Dict[str, Tuple],
        mean: List[float],
        std: List[float],
        crop_size: int = 512,
        patches_per_tile: int = 72,
        tile_buffer_size: int = 6,
        batch_size: int = 4,
        aug_cfg: Dict = None,
        seed: int = 20261128,
    ):
        self.tile_ids = list(tile_ids)
        self.tile_paths = tile_paths
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.crop_size = int(crop_size)
        self.patches_per_tile = int(patches_per_tile)
        self.tile_buffer_size = max(1, int(tile_buffer_size))
        self.batch_size = int(batch_size)
        self.aug_cfg = aug_cfg or {}
        self.seed = int(seed)

    @property
    def total_patches(self) -> int:
        return len(self.tile_ids) * self.patches_per_tile

    @property
    def num_batches(self) -> int:
        # 每组 chunk 可能会有最后一个小 batch（drop_last=False）
        n_groups = (len(self.tile_ids) + self.tile_buffer_size - 1) // self.tile_buffer_size
        total = 0
        for g in range(n_groups):
            n_tiles = min(self.tile_buffer_size, len(self.tile_ids) - g * self.tile_buffer_size)
            n_p = n_tiles * self.patches_per_tile
            total += (n_p + self.batch_size - 1) // self.batch_size
        return total

    def iter_epoch(self, epoch: int) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """按 epoch 确定性打乱影像顺序与随机裁剪坐标，逐批产出 (images, labels) 张量。"""
        rng = np.random.default_rng(self.seed + epoch * 1009)
        order = list(self.tile_ids)
        rng.shuffle(order)

        cs = self.crop_size
        for start in range(0, len(order), self.tile_buffer_size):
            group_ids = order[start : start + self.tile_buffer_size]
            images_buf = []
            labels_buf = []
            for tid in group_ids:
                img_path, lbl_path = self.tile_paths[tid]
                images_buf.append(tifffile.imread(str(img_path)))
                labels_buf.append(tifffile.imread(str(lbl_path)))

            # 在当前影像组内生成混合的随机裁剪样本计划 (local_tile_idx, y, x)
            plan = []
            for idx, img in enumerate(images_buf):
                h, w = img.shape[:2]
                ys = rng.integers(0, h - cs + 1, size=self.patches_per_tile)
                xs = rng.integers(0, w - cs + 1, size=self.patches_per_tile)
                for y, x in zip(ys, xs):
                    plan.append((idx, int(y), int(x)))
            rng.shuffle(plan)

            for b_start in range(0, len(plan), self.batch_size):
                batch_items = plan[b_start : b_start + self.batch_size]
                xs_batch = []
                ys_batch = []
                for idx, y, x in batch_items:
                    crop_img = images_buf[idx][y : y + cs, x : x + cs, :].astype(np.float32) / 255.0
                    crop_lbl = labels_buf[idx][y : y + cs, x : x + cs]
                    crop_img, crop_lbl = augment_patch(crop_img, crop_lbl, rng, self.aug_cfg)
                    norm_img = (crop_img - self.mean[None, None, :]) / self.std[None, None, :]
                    xs_batch.append(norm_img.transpose(2, 0, 1))
                    ys_batch.append(crop_lbl.astype(np.int64))

                x_tensor = torch.from_numpy(np.stack(xs_batch, axis=0))
                y_tensor = torch.from_numpy(np.stack(ys_batch, axis=0))
                yield x_tensor, y_tensor

            del images_buf, labels_buf

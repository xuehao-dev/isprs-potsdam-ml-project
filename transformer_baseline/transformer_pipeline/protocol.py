"""共享数据协议加载与一致性校验。

严格复用小组统一划分（split.json + split.sha256）与 38 景导出单通道标签（labels_id/），
保证 SVM、Transformer 基线与后续自研改进网络使用完全相同的训练/验证/测试原图与六类口径。
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tifffile


DEFAULT_SHARED_DATA_REL = Path("大作业_李京已完成部分/svm_baseline/outputs/data")
RGBIR_DIR_NAME = "4_Ortho_RGBIR"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_shared_protocol(repo_root: Path, shared_data_dir: Path = None) -> Dict:
    """加载并严格校验共享划分、影像清单与 38 景单通道标签路径。"""
    repo_root = Path(repo_root).resolve()
    data_dir = Path(shared_data_dir).resolve() if shared_data_dir else (repo_root / DEFAULT_SHARED_DATA_REL)

    split_path = data_dir / "split.json"
    split_sha_path = data_dir / "split.sha256"
    manifest_path = data_dir / "manifest.json"
    protocol_path = data_dir / "protocol.json"
    labels_dir = data_dir / "labels_id"

    for p in (split_path, manifest_path, labels_dir):
        if not p.exists():
            raise FileNotFoundError(f"缺少共享协议文件/目录: {p}")

    split = json.loads(split_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8")) if protocol_path.exists() else {}

    actual_split_sha = sha256_file(split_path)
    if split_sha_path.exists():
        expected_sha = split_sha_path.read_text(encoding="ascii").strip()
        if actual_split_sha != expected_sha:
            raise ValueError(f"split.json 校验失败: actual={actual_split_sha}, expected={expected_sha}")

    records = {r["id"]: r for r in manifest["records"]}
    groups = [set(split[k]) for k in ("train", "val", "test")]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError("训练/验证/测试划分存在影像交叉！")
    if set.union(*groups) != set(records.keys()):
        raise ValueError("划分影像集合与 manifest 不一致！")

    # 校验所有 38 景原始 RGBIR 影像与导出单通道标签均存在
    tile_paths: Dict[str, Tuple[Path, Path]] = {}
    for tile_id, rec in records.items():
        img_path = repo_root / rec["image"]
        lbl_path = labels_dir / f"{tile_id}.tif"
        if not img_path.exists():
            raise FileNotFoundError(f"缺少原始影像: {img_path}")
        if not lbl_path.exists():
            raise FileNotFoundError(
                f"缺少导出单通道标签: {lbl_path}。"
                "请先在 svm_baseline 中运行 share_protocol.py export-labels"
            )
        tile_paths[tile_id] = (img_path, lbl_path)

    return {
        "repo_root": str(repo_root),
        "shared_data_dir": str(data_dir),
        "split_sha256": actual_split_sha,
        "seed": int(split.get("seed", 20261128)),
        "split": split,
        "manifest": manifest,
        "protocol": protocol,
        "records": records,
        "tile_paths": tile_paths,
    }


def compute_or_load_train_band_stats(ctx: Dict, out_path: Path) -> Dict:
    """仅在 26 景训练集上计算 4 波段（R, G, B, NIR）均值与标准差（归一化到 [0, 1]）。

    严格不触碰验证集与测试集，避免任何形式的数据泄漏。
    """
    out_path = Path(out_path)
    if out_path.exists():
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        if saved.get("split_sha256") == ctx["split_sha256"]:
            return saved

    train_ids: List[str] = ctx["split"]["train"]
    band_sum = np.zeros(4, dtype=np.float64)
    band_sq_sum = np.zeros(4, dtype=np.float64)
    total_pixels = 0

    for tile_id in train_ids:
        img_path, _ = ctx["tile_paths"][tile_id]
        arr = tifffile.imread(str(img_path))  # (H, W, 4), uint8, R/G/B/NIR
        if arr.ndim != 3 or arr.shape[2] != 4:
            raise ValueError(f"{tile_id} 非 4 通道 RGBIR 影像: {arr.shape}")
        flat = arr.reshape(-1, 4).astype(np.float64) / 255.0
        band_sum += flat.sum(axis=0)
        band_sq_sum += (flat * flat).sum(axis=0)
        total_pixels += flat.shape[0]

    mean = band_sum / total_pixels
    var = np.maximum(band_sq_sum / total_pixels - mean * mean, 1e-12)
    std = np.sqrt(var)

    stats = {
        "split_sha256": ctx["split_sha256"],
        "computed_on": "train_only",
        "n_train_images": len(train_ids),
        "total_train_pixels": int(total_pixels),
        "bands": ["R", "G", "B", "NIR"],
        "scale": "0..1 (raw uint8 / 255.0)",
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
    }
    write_json(out_path, stats)
    return stats

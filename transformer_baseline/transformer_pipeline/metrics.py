"""固定六类的语义分割评价模块，与 svm_pipeline/metrics.py 口径完全一致。"""

import csv
import json
from pathlib import Path

import numpy as np


CLASS_NAMES = ["不透水面", "建筑物", "低矮植被", "树木", "汽车", "背景/其他"]
CLASS_NAMES_EN = ["Impervious", "Building", "Low Veg", "Tree", "Car", "Clutter/Bg"]
CLASS_COLORS = np.array(
    [
        [255, 255, 255],  # 0 不透水面
        [0, 0, 255],      # 1 建筑物
        [0, 255, 255],    # 2 低矮植被
        [0, 255, 0],      # 3 树木
        [255, 255, 0],    # 4 汽车
        [255, 0, 0],      # 5 背景/其他
    ],
    dtype=np.uint8,
)
N_CLASSES = 6
IGNORE_INDEX = 255


def confusion_from_arrays(y_true, y_pred, valid=None) -> np.ndarray:
    """计算 6×6 混淆矩阵：行=真值，列=预测。仅忽略真值 255 或 valid=False 位置。"""
    truth = np.asarray(y_true)
    prediction = np.asarray(y_pred)
    if truth.shape != prediction.shape:
        raise ValueError(f"真值形状 {truth.shape} 与预测形状 {prediction.shape} 不一致")
    if valid is None:
        mask = truth != IGNORE_INDEX
    else:
        mask = np.asarray(valid, dtype=bool)
        if mask.shape != truth.shape:
            raise ValueError("valid 掩膜与真值形状不一致")
        mask = mask & (truth != IGNORE_INDEX)
    truth = truth[mask]
    prediction = prediction[mask]
    for name, values in (("真值", truth), ("预测", prediction)):
        if np.any(values < 0) or np.any(values >= N_CLASSES):
            raise ValueError(f"{name} 存在非 0~5 的有效类别编码")
    flat = truth.astype(np.int64) * N_CLASSES + prediction.astype(np.int64)
    return np.bincount(flat, minlength=N_CLASSES * N_CLASSES).reshape(N_CLASSES, N_CLASSES)


def _safe_ratio(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator != 0,
    )


def metrics_from_confusion(cm) -> dict:
    """基于累计 6×6 混淆矩阵计算全套遥感分割指标（口径与 SVM 基线完全一致）。"""
    counts = np.asarray(cm, dtype=np.int64)
    if counts.shape != (N_CLASSES, N_CLASSES):
        raise ValueError("混淆矩阵必须为 6×6")
    if np.any(counts < 0):
        raise ValueError("混淆矩阵不能包含负数")

    support = counts.sum(axis=1)
    predicted = counts.sum(axis=0)
    tp = np.diag(counts)
    total = int(counts.sum())

    precision = _safe_ratio(tp, predicted)
    recall = _safe_ratio(tp, support)
    f1 = _safe_ratio(2 * tp, support + predicted)
    union = support + predicted - tp
    iou = _safe_ratio(tp, union)
    oa = float(tp.sum() / total) if total else 0.0

    expected = (
        float(np.dot(support.astype(float), predicted.astype(float)) / (total ** 2))
        if total
        else 0.0
    )
    kappa_defined = total > 0 and not np.isclose(expected, 1.0, rtol=0, atol=1e-15)
    kappa = float((oa - expected) / (1.0 - expected)) if kappa_defined else 0.0
    present = support > 0

    per_class = []
    for c in range(N_CLASSES):
        per_class.append(
            {
                "class_id": c,
                "class_name": CLASS_NAMES[c],
                "precision": float(precision[c]),
                "recall": float(recall[c]),
                "f1": float(f1[c]),
                "iou": float(iou[c]),
                "support": int(support[c]),
                "predicted": int(predicted[c]),
                "absent_in_truth": bool(support[c] == 0),
                "precision_defined": bool(predicted[c] > 0),
                "recall_defined": bool(support[c] > 0),
                "f1_defined": bool(support[c] + predicted[c] > 0),
                "iou_defined": bool(union[c] > 0),
            }
        )

    return {
        "oa": oa,
        "kappa": kappa,
        "kappa_defined": bool(kappa_defined),
        "macro_f1": float(f1.mean()),
        "miou": float(iou.mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "total_valid_pixels": total,
        "absent_class_ids": np.flatnonzero(~present).tolist(),
        "present_class_macro_f1": float(f1[present].mean()) if np.any(present) else 0.0,
        "present_class_miou": float(iou[present].mean()) if np.any(present) else 0.0,
        "class_order": CLASS_NAMES,
        "zero_division": 0,
        "averaging_policy": "固定六类参与宏平均；未定义项置零。present_class_* 仅作补充，不能替代六类结果。",
        "confusion_orientation": "rows=true, columns=predicted",
        "per_class": per_class,
    }


def save_metrics(cm, out_dir: Path, prefix: str = "SegFormer-B1") -> dict:
    """保存 JSON、逐类 CSV、6×6 混淆矩阵 CSV，格式与 SVM 基线完全兼容。"""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    result = metrics_from_confusion(cm)
    with (folder / f"{prefix}_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    with (folder / f"{prefix}_per_class.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result["per_class"][0].keys()))
        writer.writeheader()
        writer.writerows(result["per_class"])
    with (folder / f"{prefix}_confusion.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true/predicted"] + CLASS_NAMES)
        for name, row in zip(CLASS_NAMES, np.asarray(cm, dtype=np.int64)):
            writer.writerow([name] + [int(x) for x in row])
    return result


def colorize_labels(label_map: np.ndarray) -> np.ndarray:
    """将单通道 0..5 标签图映射为官方 RGB 彩色图（255 映射为黑色）。"""
    rgb = np.zeros(label_map.shape + (3,), dtype=np.uint8)
    valid = (label_map >= 0) & (label_map < N_CLASSES)
    rgb[valid] = CLASS_COLORS[label_map[valid]]
    return rgb

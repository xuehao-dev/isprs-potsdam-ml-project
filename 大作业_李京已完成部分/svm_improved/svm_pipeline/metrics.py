"""固定六类的语义分割评价；以全幅累计混淆矩阵为唯一统计基础。"""

import csv
import json
from pathlib import Path

import numpy as np


CLASS_NAMES = ["不透水面", "建筑物", "低矮植被", "树木", "汽车", "背景/其他"]
CLASS_COLORS = np.array(
    [[255, 255, 255], [0, 0, 255], [0, 255, 255], [0, 255, 0],
     [255, 255, 0], [255, 0, 0]], dtype=np.uint8
)
N_CLASSES = 6
IGNORE_INDEX = 255


def confusion_from_arrays(y_true, y_pred, valid=None):
    """行是真值，列是预测。仅忽略真值 255 或显式 valid=False 的位置。"""
    truth = np.asarray(y_true)
    prediction = np.asarray(y_pred)
    if truth.shape != prediction.shape:
        raise ValueError("真值与预测的形状必须相同")
    if valid is None:
        mask = truth != IGNORE_INDEX
    else:
        mask = np.asarray(valid, dtype=bool)
        if mask.shape != truth.shape:
            raise ValueError("valid 掩膜与真值的形状必须相同")
        mask = mask & (truth != IGNORE_INDEX)
    truth = truth[mask]
    prediction = prediction[mask]
    for name, values in [("真值", truth), ("预测", prediction)]:
        if (not np.all(np.isfinite(values)) or
                np.any(values < 0) or np.any(values >= N_CLASSES) or
                np.any(values != np.floor(values))):
            raise ValueError(name + "存在非 0～5 的有效类别编码")
    flat = truth.astype(np.int64) * N_CLASSES + prediction.astype(np.int64)
    return np.bincount(flat, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)


def _safe_ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator != 0)


def metrics_from_confusion(cm):
    """六类始终参与 Macro-F1/mIoU；分母为零项按 0 计，同时保存缺失标志。"""
    counts = np.asarray(cm)
    if counts.shape != (N_CLASSES, N_CLASSES):
        raise ValueError("混淆矩阵必须为 6×6")
    if (not np.all(np.isfinite(counts)) or np.any(counts < 0) or
            np.any(counts != np.floor(counts))):
        raise ValueError("混淆矩阵必须为非负整数计数")
    counts = counts.astype(np.int64)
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
    # 转为浮点后点积，避免大幅影像的 N² 超出 int64。
    expected = float(np.dot(support.astype(float), predicted.astype(float)) / total ** 2) if total else 0.0
    kappa_defined = total > 0 and not np.isclose(expected, 1.0, rtol=0, atol=1e-15)
    kappa = float((oa - expected) / (1.0 - expected)) if kappa_defined else 0.0
    present = support > 0
    per_class = []
    for c in range(N_CLASSES):
        per_class.append({
            "class_id": c, "class_name": CLASS_NAMES[c],
            "precision": float(precision[c]), "recall": float(recall[c]),
            "f1": float(f1[c]), "iou": float(iou[c]),
            "support": int(support[c]), "predicted": int(predicted[c]),
            "absent_in_truth": bool(support[c] == 0),
            "precision_defined": bool(predicted[c] > 0),
            "recall_defined": bool(support[c] > 0),
            "f1_defined": bool(support[c] + predicted[c] > 0),
            "iou_defined": bool(union[c] > 0),
        })
    return {
        "oa": oa, "kappa": kappa, "kappa_defined": bool(kappa_defined),
        "macro_f1": float(f1.mean()), "miou": float(iou.mean()),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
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


def save_metrics(cm, out_dir, prefix="metrics"):
    """保存 JSON、逐类 CSV、6×6 CSV；返回与 JSON 相同的指标字典。"""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    result = metrics_from_confusion(cm)
    with (folder / (prefix + "_metrics.json")).open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with (folder / (prefix + "_per_class.csv")).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["per_class"][0]))
        writer.writeheader()
        writer.writerows(result["per_class"])
    with (folder / (prefix + "_confusion.csv")).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true/predicted"] + CLASS_NAMES)
        for name, row in zip(CLASS_NAMES, np.asarray(cm)):
            writer.writerow([name] + [int(x) for x in row])
    return result

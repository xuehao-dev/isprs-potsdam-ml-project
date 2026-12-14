"""从真实实验记录生成可直接用于报告的静态图。"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np

from .metrics import CLASS_COLORS, CLASS_NAMES


def _configure():
    candidates = [Path("C:/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/simhei.ttf")]
    for candidate in candidates:
        if candidate.exists():
            font_manager.fontManager.addfont(str(candidate))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(candidate)).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})


_configure()


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), dpi=180, bbox_inches="tight")
    plt.close(fig)


def _records(rows):
    if hasattr(rows, "to_dict"):
        return rows.to_dict("records")
    return list(rows)


def plot_confusion(cm, path, title="SVM 六分类混淆矩阵"):
    cm = np.asarray(cm)
    if cm.shape != (6, 6):
        raise ValueError("混淆矩阵必须为 6×6")
    totals = cm.sum(axis=1, keepdims=True)
    rates = np.divide(cm, totals, out=np.zeros((6, 6), dtype=float), where=totals != 0)
    fig, ax = plt.subplots(figsize=(8.7, 7.1))
    heat = ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for row in range(6):
        for col in range(6):
            ax.text(col, row, "{:,}\n{:.1%}".format(int(cm[row, col]), rates[row, col]),
                    ha="center", va="center", fontsize=8,
                    color="white" if rates[row, col] > .55 else "#202020")
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels(CLASS_NAMES, rotation=25, ha="right"); ax.set_yticklabels(CLASS_NAMES)
    ax.set(xlabel="预测类别", ylabel="真实类别", title=title + "\n计数与行归一化比例")
    fig.colorbar(heat, ax=ax, label="占真实类别比例", shrink=.8)
    fig.tight_layout()
    _save(fig, path)


def plot_class_metrics(metrics, path, title="SVM 各类别性能"):
    per_class = metrics["per_class"]
    fig, ax = plt.subplots(figsize=(10, 5.3))
    x = np.arange(6)
    for offset, (key, label, color) in enumerate([
            ("precision", "Precision", "#4477AA"), ("recall", "Recall", "#66CCEE"),
            ("f1", "F1", "#228833"), ("iou", "IoU", "#CCBB44")]):
        ax.bar(x + (offset - 1.5) * .19, [r[key] for r in per_class], .19, label=label, color=color)
    ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES)
    ax.set(ylim=(0, 1.06), ylabel="指标值", title=title)
    ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.12))
    fig.tight_layout()
    _save(fig, path)


def plot_feature_comparison(rows, path):
    rows = _records(rows)
    if not rows:
        raise ValueError("特征比较记录不能为空")
    fig, ax = plt.subplots(figsize=(8.7, 5.2))
    x = np.arange(len(rows))
    for offset, (key, label, color) in enumerate([
            ("oa", "OA", "#4477AA"), ("macro_f1", "Macro-F1", "#228833"), ("miou", "mIoU", "#CCBB44")]):
        values = [float(row[key]) for row in rows]
        bars = ax.bar(x + (offset - 1) * .24, values, .24, label=label, color=color)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + .012,
                    "{:.3f}".format(value), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([r["feature_set"] for r in rows])
    ax.set(ylim=(0, 1.10), ylabel="指标值", xlabel="特征组合", title="不同特征组合的六分类性能")
    ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True); ax.legend(ncol=3)
    fig.tight_layout()
    _save(fig, path)


def plot_search(rows, path):
    rows = _records(rows)
    if not rows:
        raise ValueError("超参数搜索记录不能为空")
    sets = list(dict.fromkeys(str(r.get("feature_set", "SVM")) for r in rows))
    cols = 2 if len(sets) > 1 else 1
    fig, axes = plt.subplots(int(np.ceil(len(sets) / cols)), cols,
                             figsize=(7 * cols, 3.8 * int(np.ceil(len(sets) / cols))), squeeze=False)
    for ax, feature_set in zip(axes.ravel(), sets):
        part = [r for r in rows if str(r.get("feature_set", "SVM")) == feature_set]
        xs = np.arange(len(part))
        colors = ["#4477AA" if str(r["kernel"]) == "linear" else "#228833" if str(r["kernel"]) == "rbf" else "#AA3377" for r in part]
        labels = ["{} C={}\nγ={}".format(r["kernel"], r["C"], r.get("gamma", "—")) for r in part]
        ax.bar(xs, [float(r["mean_test_score"]) for r in part], color=colors,
               yerr=[float(r.get("std_test_score", 0)) for r in part], capsize=2)
        ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=7)
        ax.set(title=feature_set, ylabel="分组交叉验证 Macro-F1", ylim=(0, 1))
        ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True)
    for ax in axes.ravel()[len(sets):]:
        ax.set_visible(False)
    fig.suptitle("SVC 核函数与超参数搜索（误差线为各折标准差）")
    fig.tight_layout(rect=(0, 0, 1, .95))
    _save(fig, path)


def plot_learning_curve(rows, path):
    rows = sorted(_records(rows), key=lambda r: int(r["n_samples"]))
    if not rows:
        raise ValueError("学习曲线记录不能为空")
    fig, ax = plt.subplots(figsize=(8.2, 4.9))
    xs = [int(r["n_samples"]) for r in rows]
    line1 = ax.plot(xs, [float(r["cv_macro_f1"]) for r in rows], "o-", color="#4477AA", label="分组 CV Macro-F1")
    ax.set(xlabel="训练样本数量", ylabel="分组 CV Macro-F1", ylim=(0, 1), title="训练样本规模与性能及耗时")
    ax.grid(alpha=.2)
    time_ax = ax.twinx()
    line2 = time_ax.plot(xs, [float(r["fit_seconds"]) for r in rows], "s--", color="#CC6677", label="每折平均拟合耗时")
    time_ax.set_ylabel("拟合耗时（秒）")
    lines = line1 + line2
    ax.legend(lines, [line.get_label() for line in lines], loc="best")
    fig.tight_layout()
    _save(fig, path)


def _colorize(labels):
    labels = np.asarray(labels)
    valid = (labels >= 0) & (labels < 6)
    if np.any(~valid & (labels != 255)):
        raise ValueError("标签预览存在非 0～5/255 编码")
    output = np.full(labels.shape + (3,), 135, dtype=np.uint8)
    output[valid] = CLASS_COLORS[labels[valid].astype(int)]
    return output


def plot_segmentation(rgb, truth, pred, path, title="SVM 六分类语义分割结果"):
    rgb = np.asarray(rgb)
    truth = np.asarray(truth); pred = np.asarray(pred)
    if truth.shape != pred.shape or rgb.shape[:2] != truth.shape or rgb.ndim != 3 or rgb.shape[-1] < 3:
        raise ValueError("RGB、真值、预测预览的空间形状必须一致")
    rgb = rgb[..., :3]
    valid = (truth != 255) & (pred != 255)
    difference = np.full(truth.shape + (3,), 135, dtype=np.uint8)
    difference[valid] = [245, 245, 245]
    difference[valid & (truth != pred)] = [210, 35, 100]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 10.6))
    for ax, data, subtitle in zip(axes.ravel(), [rgb, _colorize(truth), _colorize(pred), difference],
                                  ["RGB 影像", "真实标签", "SVM 预测", "差异图（洋红为误分，浅灰为正确）"]):
        ax.imshow(data, interpolation="nearest")
        ax.set_title(subtitle); ax.set_axis_off()
    legend = [Patch(facecolor=color / 255., edgecolor="#555555", label=name)
              for color, name in zip(CLASS_COLORS, CLASS_NAMES)]
    legend.append(Patch(facecolor="#878787", label="无效/忽略像素"))
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, .005))
    fig.suptitle(title)
    fig.tight_layout(rect=(0, .065, 1, .96))
    _save(fig, path)


def plot_data_distributions(manifest, split, sampling, out_dir):
    """只使用已审计完整计数和真实抽样计数，生成类别分布图及原始 CSV。"""
    out_dir = Path(out_dir)
    figures = out_dir / "figures"
    data = out_dir / "data"
    data.mkdir(parents=True, exist_ok=True)
    produced = []

    def checked_counts(values, source):
        counts = np.asarray(values)
        if (counts.shape != (6,) or not np.all(np.isfinite(counts)) or
                np.any(counts < 0) or np.any(counts != np.floor(counts))):
            raise ValueError("{} 必须包含六个非负整数像素计数".format(source))
        return counts.astype(np.int64)

    def save_distribution(records, destination):
        with destination.open("w", encoding="utf-8-sig", newline="") as stream:
            fields = ["subset", "class_id", "class_name", "pixels", "subset_pixels", "proportion", "n_images"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)

    def chart(parts, title, destination):
        fig, ax = plt.subplots(figsize=(10, 5.8))
        xs = np.arange(6)
        width = .78 / len(parts)
        palette = ["#4477AA", "#228833", "#EE7733"]
        maximum = 0.0
        for i, (_, label, counts) in enumerate(parts):
            total = int(counts.sum())
            ratios = counts.astype(float) / total if total else np.zeros(6)
            maximum = max(maximum, float(ratios.max()))
            bars = ax.bar(xs + (i - (len(parts) - 1) / 2) * width, ratios, width,
                          label="{}（n={}）".format(label, "{:,}".format(total)), color=palette[i])
            for bar, value in zip(bars, ratios):
                ax.text(bar.get_x() + bar.get_width() / 2, value + .005, "{:.1%}".format(value),
                        ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels(CLASS_NAMES)
        ax.set(xlabel="固定六分类", ylabel="占该子集有效像素的比例", title=title,
               ylim=(0, max(.25, maximum * 1.25)))
        from matplotlib.ticker import PercentFormatter
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=len(parts), frameon=False)
        fig.tight_layout()
        _save(fig, destination)
        produced.append(destination)

    if manifest.get("records") and split.get("statistics"):
        rows, parts = [], []
        by_id = {record["id"]: record for record in manifest["records"]}
        for key, label in [("train", "训练集"), ("val", "验证集"), ("test", "测试集")]:
            stats = split["statistics"][key]
            counts = checked_counts(stats["class_counts"], key)
            actual = np.sum([checked_counts(by_id[i]["class_counts"], i) for i in split[key]], axis=0)
            if not np.array_equal(counts, actual):
                raise ValueError("{} 划分统计与 manifest 原图计数不一致".format(key))
            total = int(counts.sum())
            for class_id, count in enumerate(counts):
                rows.append(dict(subset=key, class_id=class_id, class_name=CLASS_NAMES[class_id],
                                 pixels=int(count), subset_pixels=total,
                                 proportion=float(count / total) if total else 0,
                                 n_images=len(split[key])))
            parts.append((key, label, counts))
        save_distribution(rows, data / "subset_class_distribution.csv")
        chart(parts, "原始影像划分后的六类像素分布（全幅审计）", figures / "dataset_distribution.png")

    subsets = sampling.get("subsets", {})
    if "train" in subsets and "uniform" in subsets:
        rows, parts = [], []
        for key, label in [("train", "类别等额训练抽样"), ("uniform", "普通均匀训练抽样")]:
            counts = checked_counts(subsets[key]["class_counts"], key)
            total = int(counts.sum())
            if total != int(subsets[key]["n_samples"]):
                raise ValueError("{} 抽样类别计数与 n_samples 不一致".format(key))
            for class_id, count in enumerate(counts):
                rows.append(dict(subset=key, class_id=class_id, class_name=CLASS_NAMES[class_id],
                                 pixels=int(count), subset_pixels=total,
                                 proportion=float(count / total) if total else 0,
                                 n_images=len(subsets[key].get("image_counts", {}))))
            parts.append((key, label, counts))
        save_distribution(rows, data / "sample_class_distribution.csv")
        chart(parts, "两种训练抽样的实际六类分布", figures / "sample_distribution.png")
    return produced

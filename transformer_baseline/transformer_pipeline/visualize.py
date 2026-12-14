"""Transformer 基线可视化模块（训练曲线、统一色标混淆矩阵、SVM 对比图、全幅及局部误差图）。"""

import csv
import json
import logging
from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import tifffile

from .metrics import CLASS_COLORS, CLASS_NAMES, N_CLASSES, colorize_labels


def _setup_fonts() -> None:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _read_confusion_csv(path: Path) -> np.ndarray:
    rows = []
    with Path(path).open("r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for r in reader:
            rows.append([int(v) for v in r[1 : 1 + N_CLASSES]])
    return np.asarray(rows, dtype=np.int64)


def plot_training_curves(history_csv: Path, summary_json: Path, out_png: Path) -> None:
    """绘制训练/验证损失曲线与验证集 mIoU / OA / Macro-F1 收敛曲线。"""
    _setup_fonts()
    rows = list(csv.DictReader(Path(history_csv).open("r", encoding="utf-8-sig")))
    if not rows:
        return
    summary = json.loads(Path(summary_json).read_text(encoding="utf-8"))
    best_ep = int(summary["best_epoch"])

    epochs = [int(r["epoch"]) for r in rows]
    tr_loss = [float(r["train_loss"]) for r in rows]
    va_loss = [float(r["val_loss"]) for r in rows]
    va_oa = [float(r["val_oa"]) * 100.0 for r in rows]
    va_f1 = [float(r["val_macro_f1"]) * 100.0 for r in rows]
    va_miou = [float(r["val_miou"]) * 100.0 for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=180)

    ax = axes[0]
    ax.plot(epochs, tr_loss, "-o", markersize=3.5, linewidth=1.8, color="#1f77b4", label="训练 Loss")
    ax.plot(epochs, va_loss, "-s", markersize=3.5, linewidth=1.8, color="#d62728", label="验证 Loss")
    ax.axvline(best_ep, color="#2ca02c", linestyle="--", linewidth=1.3, label=f"最优 Epoch ({best_ep})")
    ax.set_title("SegFormer-B1 训练与验证损失曲线", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)

    ax = axes[1]
    ax.plot(epochs, va_oa, "-o", markersize=3.5, linewidth=1.8, color="#1f77b4", label="验证 OA (%)")
    ax.plot(epochs, va_f1, "-^", markersize=3.5, linewidth=1.8, color="#ff7f0e", label="验证 Macro-F1 (%)")
    ax.plot(epochs, va_miou, "-s", markersize=3.5, linewidth=2.0, color="#2ca02c", label="验证 mIoU (%)")
    ax.axvline(best_ep, color="#2ca02c", linestyle="--", linewidth=1.3)
    best_idx = epochs.index(best_ep)
    ax.annotate(
        f"Best mIoU={va_miou[best_idx]:.2f}%",
        xy=(best_ep, va_miou[best_idx]),
        xytext=(max(1, best_ep - 6.5), va_miou[best_idx] + 3.2),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.3),
        fontsize=9.5,
        color="#1b6e1b",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2ca02c", alpha=0.9),
    )
    ax.set_title("全验证集（6景/216M像素）精度收敛曲线", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("指标 (%)")
    ax.set_ylim(60, 93)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True, loc="lower right")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def _draw_confusion_ax(ax, cm: np.ndarray, title: str, show_ylabel: bool = True):
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    norm = cm / row_sums * 100.0
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=100.0, aspect="equal")
    ax.set_xticks(range(N_CLASSES))
    ax.set_yticks(range(N_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=9)
    if show_ylabel:
        ax.set_yticklabels(CLASS_NAMES, fontsize=9)
        ax.set_ylabel("真实类别 (True)", fontsize=10)
    else:
        ax.set_yticklabels([])
    ax.set_xlabel("预测类别 (Predicted)", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")

    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            val = norm[i, j]
            cnt_m = cm[i, j] / 1e6
            txt = f"{val:.1f}%\n({cnt_m:.2f}M)"
            color = "white" if val >= 55.0 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=color)
    return im


def plot_confusion_matrices(tf_cm_csv: Path, svm_cm_csv: Optional[Path], figures_dir: Path, model_name: str) -> None:
    """绘制单独的 SegFormer 混淆矩阵，以及与 SVM-4 统一色标并排对比混淆矩阵。"""
    _setup_fonts()
    tf_cm = _read_confusion_csv(tf_cm_csv)

    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=180)
    im = _draw_confusion_ax(ax, tf_cm, f"{model_name} 独立测试集混淆矩阵（行归一化 % / 百万像素）")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("召回比例 (%)", fontsize=9)
    plt.tight_layout()
    fig.savefig(figures_dir / f"{model_name}_confusion.png", bbox_inches="tight")
    plt.close(fig)

    if svm_cm_csv is not None and svm_cm_csv.exists():
        svm_cm = _read_confusion_csv(svm_cm_csv)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=180)
        _draw_confusion_ax(axes[0], svm_cm, "SVM-4 基线（n=1800, 26D）混淆矩阵", show_ylabel=True)
        im = _draw_confusion_ax(axes[1], tf_cm, f"{model_name} 基线混淆矩阵", show_ylabel=False)
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
        cbar.set_label("行归一化比例 (%)", fontsize=10)
        fig.suptitle("同一测试集（6 景 / 216,000,000 像素）统一色标混淆矩阵对比", fontsize=12.5, fontweight="bold", y=1.02)
        fig.savefig(figures_dir / "svm_vs_segformer_confusion.png", bbox_inches="tight")
        plt.close(fig)


def plot_metrics_comparison(comp_json: Path, out_png: Path) -> None:
    """绘制总指标与六类 F1/IoU 对比柱状图。"""
    _setup_fonts()
    comp = json.loads(Path(comp_json).read_text(encoding="utf-8"))
    rows = comp["rows"]
    if not rows:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=180)
    colors = ["#7f8c8d", "#3498db", "#e74c3c", "#2ecc71"]

    # 左图：四大总体指标
    ax = axes[0]
    overall_keys = [("oa", "OA"), ("kappa", "Kappa"), ("macro_f1", "Macro-F1"), ("miou", "mIoU")]
    x = np.arange(len(overall_keys))
    width = 0.72 / len(rows)
    for idx, r in enumerate(rows):
        vals = [r[k] * 100.0 for k, _ in overall_keys]
        bars = ax.bar(x + (idx - (len(rows) - 1) / 2) * width, vals, width=width, label=r["model"], color=colors[idx % len(colors)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in overall_keys], fontsize=10)
    ax.set_ylim(0, 114)
    ax.set_ylabel("分数 (% / ×100)")
    ax.set_title("总体评价指标横向对比", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right", frameon=True)

    # 右图：逐类 IoU 对比
    ax = axes[1]
    x2 = np.arange(N_CLASSES)
    for idx, r in enumerate(rows):
        vals = [r[f"iou_{c}"] * 100.0 for c in CLASS_NAMES]
        bars = ax.bar(x2 + (idx - (len(rows) - 1) / 2) * width, vals, width=width, label=r["model"], color=colors[idx % len(colors)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x2)
    ax.set_xticklabels(CLASS_NAMES, rotation=20, ha="right", fontsize=9.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("逐类 IoU (%)")
    ax.set_title("六类地物逐类 IoU 横向对比", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right", frameon=True)

    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def _legend_handles():
    return [
        mpatches.Patch(facecolor=CLASS_COLORS[i] / 255.0, edgecolor="black", linewidth=0.5, label=f"{i}: {CLASS_NAMES[i]}")
        for i in range(N_CLASSES)
    ]


def plot_full_tile_segmentations(ctx: Dict, out_dir: Path, model_name: str, stride_vis: int = 6) -> None:
    """绘制全部 6 景测试影像的全幅定性对比图（原图 | 真值 | SVM-4 | SegFormer-B1 | SegFormer 错分图）。"""
    _setup_fonts()
    repo_root = Path(ctx["repo_root"])
    figures_dir = Path(out_dir) / "figures"
    tiles_dir = Path(out_dir) / "test" / "tiles"

    for tile_id in ctx["split"]["test"]:
        img_path, lbl_path = ctx["tile_paths"][tile_id]
        tf_pred_path = tiles_dir / tile_id / f"{model_name}.tif"
        svm_pred_path = repo_root / f"大作业_李京已完成部分/svm_baseline/outputs/test/tiles/{tile_id}/SVM-4.tif"

        img = tifffile.imread(str(img_path))[::stride_vis, ::stride_vis, :3]
        lbl = tifffile.imread(str(lbl_path))[::stride_vis, ::stride_vis]
        tf_pred = tifffile.imread(str(tf_pred_path))[::stride_vis, ::stride_vis]

        panels = [
            ("原始影像 (RGB)", img),
            ("真值标签 (GT)", colorize_labels(lbl)),
        ]
        if svm_pred_path.exists():
            svm_pred = tifffile.imread(str(svm_pred_path))[::stride_vis, ::stride_vis]
            panels.append(("SVM-4 基线预测", colorize_labels(svm_pred)))
        panels.append((f"{model_name} 预测", colorize_labels(tf_pred)))

        # 错分高亮图：正确位置淡化原图，错分位置标亮品红色
        err_vis = (img.astype(np.float32) * 0.45 + 110.0 * 0.55).astype(np.uint8)
        wrong = (lbl != 255) & (tf_pred != lbl)
        err_vis[wrong] = np.array([220, 20, 60], dtype=np.uint8)
        err_rate = float(wrong.mean() * 100.0)
        panels.append((f"{model_name} 错分图 (错分 {err_rate:.2f}%)", err_vis))

        n = len(panels)
        fig, axes = plt.subplots(1, n, figsize=(3.8 * n, 4.3), dpi=160)
        for ax, (title, arr) in zip(axes, panels):
            ax.imshow(arr)
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.axis("off")

        fig.legend(
            handles=_legend_handles(),
            loc="lower center",
            ncol=6,
            fontsize=8.5,
            frameon=True,
            bbox_to_anchor=(0.5, -0.02),
        )
        fig.suptitle(f"ISPRS Potsdam 测试影像 {tile_id} 全幅定性对比", fontsize=12, fontweight="bold", y=0.99)
        plt.tight_layout(rect=[0, 0.06, 1, 0.95])
        fig.savefig(figures_dir / f"{model_name}_{tile_id}_segmentation.png", bbox_inches="tight")
        plt.close(fig)


def plot_hard_detail_regions(ctx: Dict, out_dir: Path, model_name: str) -> None:
    """复用李京审计锁定的难分区域坐标（建筑边界、汽车小目标、植被与阴影），绘制原生分辨率局部放大对比图。"""
    _setup_fonts()
    repo_root = Path(ctx["repo_root"])
    regions_json = repo_root / "大作业_李京已完成部分/svm_baseline/outputs/data/visualization_regions.json"
    if not regions_json.exists():
        logging.warning("未找到共享难分区域文件: %s，跳过局部放大图", regions_json)
        return

    regions_data = json.loads(regions_json.read_text(encoding="utf-8"))
    regions = regions_data.get("regions", regions_data) if isinstance(regions_data, dict) else regions_data
    figures_dir = Path(out_dir) / "figures"
    tiles_dir = Path(out_dir) / "test" / "tiles"

    for reg in regions:
        key = reg.get("region") or reg.get("key") or reg.get("name") or "region"
        tile_id = reg.get("id") or reg["tile_id"]
        r0 = int(reg.get("row", reg.get("row_start", 0)))
        c0 = int(reg.get("col", reg.get("col_start", 0)))
        h = int(reg.get("height", reg.get("size", 512)))
        w = int(reg.get("width", reg.get("size", 512)))
        title_cn = reg.get("title", key)

        img_path, lbl_path = ctx["tile_paths"][tile_id]
        tf_pred_path = tiles_dir / tile_id / f"{model_name}.tif"
        svm_base_path = repo_root / f"大作业_李京已完成部分/svm_baseline/outputs/test/tiles/{tile_id}/SVM-4.tif"
        svm_ms_path = repo_root / f"大作业_李京已完成部分/svm_paper_target/run_12000/test/tiles/{tile_id}/SVM-4.tif"

        img = tifffile.imread(str(img_path))[r0 : r0 + h, c0 : c0 + w, :3]
        lbl = tifffile.imread(str(lbl_path))[r0 : r0 + h, c0 : c0 + w]
        tf_pred = tifffile.imread(str(tf_pred_path))[r0 : r0 + h, c0 : c0 + w]

        panels = [("原图 (RGB)", img), ("真值标签", colorize_labels(lbl))]
        if svm_base_path.exists():
            p_b = tifffile.imread(str(svm_base_path))[r0 : r0 + h, c0 : c0 + w]
            oa_b = float((p_b == lbl).mean() * 100.0)
            panels.append((f"SVM-4 基线 (OA {oa_b:.1f}%)", colorize_labels(p_b)))
        if svm_ms_path.exists():
            p_m = tifffile.imread(str(svm_ms_path))[r0 : r0 + h, c0 : c0 + w]
            oa_m = float((p_m == lbl).mean() * 100.0)
            panels.append((f"SVM-4 改进 (OA {oa_m:.1f}%)", colorize_labels(p_m)))

        oa_tf = float((tf_pred == lbl).mean() * 100.0)
        panels.append((f"{model_name} (OA {oa_tf:.1f}%)", colorize_labels(tf_pred)))

        err_vis = (img.astype(np.float32) * 0.4 + 120.0 * 0.6).astype(np.uint8)
        wrong = (lbl != 255) & (tf_pred != lbl)
        err_vis[wrong] = np.array([220, 20, 60], dtype=np.uint8)
        panels.append((f"{model_name} 错分 ({wrong.mean()*100:.1f}%)", err_vis))

        n = len(panels)
        fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 4.0), dpi=180)
        for ax, (t, arr) in zip(axes, panels):
            ax.imshow(arr)
            ax.set_title(t, fontsize=9.5, fontweight="bold")
            ax.axis("off")

        fig.legend(
            handles=_legend_handles(),
            loc="lower center",
            ncol=6,
            fontsize=8.5,
            frameon=True,
            bbox_to_anchor=(0.5, -0.02),
        )
        fig.suptitle(
            f"难分样本原生分辨率局部放大对比：{title_cn}（影像 {tile_id}, [{r0}:{r0+h}, {c0}:{c0+w}]）",
            fontsize=11.5,
            fontweight="bold",
            y=0.99,
        )
        plt.tight_layout(rect=[0, 0.07, 1, 0.94])
        fig.savefig(figures_dir / f"detail_{key}.png", bbox_inches="tight")
        plt.close(fig)


def generate_all_visualizations(ctx: Dict, out_dir: Path, cfg: Dict) -> None:
    """运行全部可视化绘图并归档至 outputs/figures/。"""
    out_dir = Path(out_dir)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    model_name = cfg["model_name"]
    repo_root = Path(ctx["repo_root"])

    plot_training_curves(
        out_dir / "training" / "training_history.csv",
        out_dir / "training" / "summary.json",
        figures_dir / "training_curves.png",
    )
    svm_cm_csv = repo_root / "大作业_李京已完成部分/svm_baseline/outputs/test/SVM-4_confusion.csv"
    plot_confusion_matrices(
        out_dir / "test" / f"{model_name}_confusion.csv",
        svm_cm_csv,
        figures_dir,
        model_name,
    )
    plot_metrics_comparison(
        out_dir / "test" / "comparison_with_svm.json",
        figures_dir / "svm_vs_segformer_metrics.png",
    )
    plot_full_tile_segmentations(ctx, out_dir, model_name)
    plot_hard_detail_regions(ctx, out_dir, model_name)
    logging.info("All figures generated in %s", figures_dir)

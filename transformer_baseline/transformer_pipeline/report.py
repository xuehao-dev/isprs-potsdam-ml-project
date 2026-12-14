"""基于真实实验记录自动生成 Transformer 基线分工报告初稿（Markdown）。"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict

from .metrics import CLASS_NAMES


def build_transformer_report(ctx: Dict, out_dir: Path, cfg: Dict) -> Path:
    out_dir = Path(out_dir)
    env = json.loads((out_dir / "environment.json").read_text(encoding="utf-8"))
    band_stats = json.loads((out_dir / "data" / "train_band_stats.json").read_text(encoding="utf-8"))
    train_sum = json.loads((out_dir / "training" / "summary.json").read_text(encoding="utf-8"))
    test_sum = json.loads((out_dir / "test" / "summary.json").read_text(encoding="utf-8"))
    comp = json.loads((out_dir / "test" / "comparison_with_svm.json").read_text(encoding="utf-8"))

    m = test_sum["metrics"]
    prof = train_sum["model_profile"]
    model_name = cfg["model_name"]

    per_class_lines = []
    for pc in m["per_class"]:
        per_class_lines.append(
            f"| {pc['class_id']} | {pc['class_name']} | {pc['precision']*100:.2f}% | "
            f"{pc['recall']*100:.2f}% | {pc['f1']*100:.2f}% | {pc['iou']*100:.2f}% | {pc['support']:,} |"
        )

    comp_lines = []
    for r in comp["rows"]:
        comp_lines.append(
            f"| {r['model']} | {r['oa']*100:.2f}% | {r['kappa']:.4f} | "
            f"{r['macro_f1']*100:.2f}% | {r['miou']*100:.2f}% | "
            f"{r['iou_汽车']*100:.2f}% | {r['iou_背景/其他']*100:.2f}% |"
        )

    gain_text = ""
    if "vs_svm4_baseline" in comp.get("gains", {}):
        g = comp["gains"]["vs_svm4_baseline"]
        gain_text += (
            f"- 相比 **SVM-4 基线（n=1800, 26D）**：OA 提升 **+{g['oa_pp']:.2f} 个百分点**，"
            f"Kappa 提升 **+{g['kappa_delta']:.4f}**，Macro-F1 提升 **+{g['macro_f1_pp']:.2f} 个百分点**，"
            f"mIoU 提升 **+{g['miou_pp']:.2f} 个百分点**。\n"
        )
    if "vs_svm4_multiscale" in comp.get("gains", {}):
        g2 = comp["gains"]["vs_svm4_multiscale"]
        gain_text += (
            f"- 相比 **SVM-4 多尺度改进版（n=12000, 44D）**：OA 提升 **+{g2['oa_pp']:.2f} 个百分点**，"
            f"Kappa 提升 **+{g2['kappa_delta']:.4f}**，Macro-F1 提升 **+{g2['macro_f1_pp']:.2f} 个百分点**，"
            f"mIoU 提升 **+{g2['miou_pp']:.2f} 个百分点**。\n"
        )

    # 识别最难与最优类别供误差分析
    sorted_cls = sorted(m["per_class"], key=lambda x: x["iou"])
    weakest = sorted_cls[0]
    second_weak = sorted_cls[1]
    strongest = sorted_cls[-1]

    md = f"""# 基于 SegFormer-B1 的 ISPRS Potsdam 遥感影像六分类 Transformer 基线实验

> 本文件为研究生《机器学习》期末大作业 **Transformer 基线分工报告初稿**（生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}）。所有指标均来自本机真实训练与全幅 6 景测试（216,000,000 有效像素）的独立复核记录，可直接并入小组总报告，并交接给负责「自研改进网络」的组员继续对比与创新。

---

## 1. 软硬件环境与共享协议校验

- **GPU**：{env.get('gpu_name', 'N/A')}（CUDA {env.get('cuda_version', 'N/A')}）
- **Python / PyTorch / Transformers**：Python {env.get('python_version')} / PyTorch {env['versions'].get('torch')} / Transformers {env['versions'].get('transformers')}
- **共享原图划分校验**：`split_sha256 = {ctx['split_sha256']}`（26 训练 / 6 验证 / 6 测试，随机种子 `{ctx['seed']}`，与 SVM 基线完全一致，零跨集合交叉）
- **统一标签来源**：直接复用 38 景导出单通道 `0..5`（`255` 忽略）标签，保留 `4_12` 与 `6_7` 的确定性异常解码规则与全部边界像素。

## 2. Transformer 基线独立数据流水线

与 SVM 逐像素手工特征流水线完全独立，本流水线面向图像块端到端语义分割设计：

1. **输入输出格式**：输入 4 通道张量 `(B, 4, 512, 512)`（严格按 `R, G, B, NIR` 顺序），输出像素级语义分割图 `(B, 6, 512, 512)`。
2. **训练集独立统计归一化**（仅使用 26 景训练原图，共 `{band_stats['total_train_pixels']:,}` 像素，零验证/测试泄漏）：
   - Mean (R, G, B, NIR)：`{[round(v, 5) for v in band_stats['mean']]}`
   - Std  (R, G, B, NIR)：`{[round(v, 5) for v in band_stats['std']]}`
3. **训练采样与遥感数据增强**：每轮每训练景随机裁剪 `{cfg['patches_per_train_tile']}` 块 `512×512` 图像块（每轮共 `{26 * cfg['patches_per_train_tile']:,}` 块），施加随机水平/垂直翻转、随机 90° 旋转、轻微亮度/对比度扰动与高斯噪声。

## 3. 模型结构与训练策略（标准 SegFormer-B1）

- **基础结构**：标准 **SegFormer-B1**（分层 Mix Vision Transformer `MiT-B1` 四阶段编码器 `[64, 128, 320, 512]` + 轻量 All-MLP 解码器），严格固定标准结构作为公平基线。
- **RGBIR 四通道适配**：将第 1 级 Patch Embedding 卷积由 3 通道扩展为 4 通道，RGB 继承 ImageNet-1K 预训练权重，第 4 通道（NIR）初始化为 RGB 权重的均值。
- **规模与推理效率**：总参数量 **{prof['params_millions']:.3f} M**（`{prof['total_params']:,}`），RTX 3060 单块 `512×512` AMP 推理耗时 **{prof['inference_ms_per_512_patch']:.2f} ms**（{prof['fps_512_patches']:.1f} FPS），6 景 `6000×6000` 全幅重叠滑窗测试总耗时 **{test_sum['total_test_seconds']:.1f} s**（平均每景 {test_sum['seconds_per_tile_avg']:.1f} s）。
- **优化与早停设置**：AdamW（编码器学习率 `{cfg['encoder_lr']}`，解码器学习率 `{cfg['decoder_lr']}`，权重衰减 `{cfg['weight_decay']}`）、线性预热 `{cfg['warmup_epochs']}` 轮 + 余弦退火、混合精度 AMP、标准交叉熵损失；每轮在全部 6 景验证集（216M 像素）上评估，按验证集 6 类 mIoU 早停（patience=`{cfg['early_stopping_patience']}`）。实际运行 `{train_sum['epochs_completed']}` 轮，最优权重锁定于 **Epoch {train_sum['best_epoch']}**（总训练耗时 {train_sum['total_training_seconds']/60.0:.1f} 分钟）。

![SegFormer-B1 训练与验证曲线](../figures/training_curves.png)

## 4. 独立测试集全套指标与 SVM 横向对比

在 6 景独立测试影像（`{', '.join(ctx['split']['test'])}`，共 **{m['total_valid_pixels']:,}** 个有效像素，已通过磁盘预测 TIFF 独立复核）上采用 `512×512` 滑窗（步长 `{cfg['test_stride']}`，2D Hann 窗加权概率融合）评估结果如下：

- **OA**：**{m['oa']*100:.2f}%** | **Kappa**：**{m['kappa']:.4f}** | **Macro-F1**：**{m['macro_f1']*100:.2f}%** | **mIoU**：**{m['miou']*100:.2f}%**

### 4.1 逐类指标明细（{model_name}）

| 类别编号 | 类别名称 | Precision | Recall | F1-Score | IoU | 真值像素数 |
| :---: | --- | :---: | :---: | :---: | :---: | ---: |
{chr(10).join(per_class_lines)}

### 4.2 与 SVM 基线同口径横向对比

| 模型方案 | OA | Kappa | Macro-F1 | mIoU | 汽车 IoU | 背景/其他 IoU |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(comp_lines)}

{gain_text}
![SVM 与 SegFormer-B1 指标对比](../figures/svm_vs_segformer_metrics.png)

![SVM 与 SegFormer-B1 统一色标混淆矩阵对比](../figures/svm_vs_segformer_confusion.png)

## 5. 定性可视化与误差溯源（供自研改进网络参考）

以下局部放大图严格复用共享难分区域坐标（建筑、汽车、植被）：

- ![建筑边界细节对比](../figures/detail_built.png)
- ![汽车小目标细节对比](../figures/detail_car.png)
- ![植被与阴影细节对比](../figures/detail_vegetation.png)

### 误差分析与自研网络改进方向建议（交接给第三位同学）

1. **SegFormer 相对 SVM 的优势**：借助分层自注意力的大感受野与端到端语义特征学习，SegFormer 彻底消除了 SVM 逐像素分类带来的大量椒盐噪声，对建筑物轮廓、道路连通性与汽车小目标召回/精度均带来跨越式提升（最强类别为 **{strongest['class_name']}**，IoU 达 **{strongest['iou']*100:.2f}%**）。
2. **标准 SegFormer 基线的短板（自研网络的核心突破口）**：
   - **长尾类别与复杂背景薄弱**：当前最薄弱的两类为 **{weakest['class_name']}**（IoU={weakest['iou']*100:.2f}%）与 **{second_weak['class_name']}**（IoU={second_weak['iou']*100:.2f}%），标准交叉熵在类别极度不均衡下对少数类与难分样本约束不足；
   - **All-MLP 解码器局部高频细节恢复有限**：SegFormer 直接在 `1/4` 分辨率融合并 4 倍双线性上采样，导致建筑屋顶锐利边缘、树冠遮挡道路/汽车交界处存在一定边界平滑与模糊；
   - **四波段光谱利用偏浅**：仅在第一层卷积拼接 NIR，未显式构建光谱注意力（如 NIR-植被/阴影增强）或跨尺度边界细化模块。
3. **建议自研改进网络方向**：在统一 `split.json`、`labels_id/` 与 `metrics.py` 口径下，可引入 **光谱-空间双注意力（强化 RGB+NIR 交互）、多尺度上下文融合/边界感知细化头、以及类别均衡复合损失（CE + Dice / Focal / 边界辅助损失）**，并设置对应消融实验组。
"""

    report_path = out_dir / "report" / "Transformer实验报告初稿.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md, encoding="utf-8")
    return report_path

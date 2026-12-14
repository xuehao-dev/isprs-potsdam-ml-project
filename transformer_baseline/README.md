# Potsdam 六分类标准 Transformer 基线（SegFormer-B1）

本模块为研究生《机器学习》期末大作业的 **标准 Transformer 基线**（由薛浩负责，分支 `xuehao`），严格复用小组统一的 ISPRS Potsdam 38 景原图划分（`26/6/6`，随机种子 `20261128`）、单通道 `0..5` 导出标签与固定六类评价口径，并与李京同学的 SVM 基线实现同口径定量/定性横向对比。

---

## 1. 模块设计要点

- **独立 Transformer 数据流水线**（`transformer_pipeline/dataset.py`）：
  - 输入为 4 通道 `RGBIR` 图像块张量 `(B, 4, 512, 512)`（波段顺序 `R, G, B, NIR`），输出像素级 6 类语义图 `(B, 6, 512, 512)`；
  - 4 波段归一化均值与标准差**仅在 26 景训练集上统计**（`outputs/data/train_band_stats.json`），零验证/测试泄漏；
  - 采用分批驻留内存的随机裁剪策略，无需磁盘预切片缓存，每轮遍历全图任意随机坐标并施加遥感增强（随机翻转、90°旋转、亮度/对比度扰动、高斯噪声）。
- **标准 SegFormer-B1 模型**（`transformer_pipeline/model.py`）：
  - 固定标准 `MiT-B1` 分层 Transformer 编码器 + All-MLP 解码器（13.68M 参数）；
  - 第 1 级 Patch Embedding 卷积核由 3 通道扩展至 4 通道：RGB 继承 ImageNet-1K 预训练权重，第 4 通道（NIR）初始化为 RGB 权重均值。
- **训练与全幅测试协议**（`train.py` / `evaluate.py`）：
  - AdamW（encoder lr `6e-5`，decoder lr `6e-4`，weight decay `0.01`）+ 线性 Warmup + 余弦退火 + AMP 混合精度；
  - 每轮在全部 6 景验证影像（216,000,000 有效像素）上验证，按验证集 6 类 mIoU 早停保存最优模型；
  - 独立测试集在全部 6 景测试影像（216,000,000 有效像素）上采用 `512×512` 重叠滑窗（步长 `256`）+ 2D Hann 窗加权概率融合推理，并对磁盘预测 TIFF 进行独立复核。

---

## 2. 快速运行与复现

推荐环境：Python 3.10 + PyTorch CUDA（本机 conda 环境 `pyth310`）。

```powershell
cd transformer_baseline

# 1. 运行单元测试（校验 4 通道模型、与 SVM 完全等价的指标函数及共享划分）
conda run -n pyth310 pytest tests -q

# 2. 一键运行全流程（统计 -> 训练 -> 6 景全幅测试 -> 可视化 -> 生成报告初稿）
conda run -n pyth310 python run_transformer.py all --root .. --out outputs --config configs/segformer_b1.json

# 也可以按阶段单独运行：
conda run -n pyth310 python run_transformer.py stats     --root .. --out outputs
conda run -n pyth310 python run_transformer.py train     --root .. --out outputs --config configs/segformer_b1.json
conda run -n pyth310 python run_transformer.py evaluate  --root .. --out outputs --config configs/segformer_b1.json
conda run -n pyth310 python run_transformer.py visualize --root .. --out outputs --config configs/segformer_b1.json
conda run -n pyth310 python run_transformer.py report    --root .. --out outputs --config configs/segformer_b1.json
```

---

## 3. 交接给「自研改进网络」同学的统一接口

第三位同学在开发自研改进网络与消融实验时，可直接复用本模块中已验证的以下组件与产物：

1. **共享划分与标签加载**：直接调用 `transformer_pipeline.protocol.load_shared_protocol(repo_root)` 与 `outputs/data/train_band_stats.json`，即可零误差对齐 `split.json`、`split.sha256` 与 38 景 `labels_id/*.tif`。
2. **统一 6 类评价函数**：直接调用 `transformer_pipeline.metrics.confusion_from_arrays` / `metrics_from_confusion` / `save_metrics`（单元测试已保证与李京 `svm_pipeline/metrics.py` 数值精度 $10^{-14}$ 级完全一致）。
3. **全幅测试集基线记录**：
   - SVM-4 基线：`大作业_李京已完成部分/svm_baseline/outputs/test/SVM-4_metrics.json`
   - SVM-4 多尺度改进版：`大作业_李京已完成部分/svm_paper_target/run_12000/test/SVM-4_metrics.json`
   - SegFormer-B1 基线：`transformer_baseline/outputs/test/SegFormer-B1_metrics.json` 与 `outputs/training/training_history.csv`（可直接用于三模型同图训练曲线对比！）
4. **标准 SegFormer 的已知短板**（详见 `outputs/report/Transformer实验报告初稿.md`）：
   - 少数类（汽车、背景/其他）在标准交叉熵下仍有显著提升空间；
   - All-MLP 解码器在 1/4 尺度直接双线性上采样，建筑与树木交界边缘有轻微平滑；
   - 4 波段仅在输入层拼接，可重点探索光谱-空间注意力、多尺度融合、边界感知细化头与类别均衡复合损失（CE + Dice / Boundary Loss）。

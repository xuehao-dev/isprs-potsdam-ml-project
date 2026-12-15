# Potsdam 六分类 SVM 基线

本项目使用真实 `sklearn.svm.SVC` 完成 RGBIR 遥感像素分类，包括全像素审计、原始影像级划分、四组手工特征、按影像分组的交叉验证调参、验证集选择、完整测试区域预测、统一指标、可视化与中文报告。所有结果来自输出目录中的实际记录；未运行阶段明确标记，参考论文数值不作为实验结果。

原始数据和其他组员的代码不在本项目中修改。项目应放在数据集根目录下；入口也支持 `--root` 指定更高层目录，自动寻找大小写不敏感的 `4_Ortho_RGBIR` 与 `5_labels_all`。

## 环境配置

本次依赖目标为 Python 3.9，精确版本见 `requirements.txt`；实际软硬件、内存与磁盘检查见运行输出。SVC 使用 CPU。Windows PowerShell 示例（先进入此目录）：

```powershell
cd 'G:\机器学习课程\svm_baseline'
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果该虚拟环境已由本机实验准备好，直接使用 `.\.venv\Scripts\python.exe`，无需重复创建。数据集根目录中原有不完整 `.venv` 与此项目虚拟环境不同。

## 完整运行与分阶段运行

本机最终运行配置为 `experiment_config.json`；默认配置入口仍为 `configs/cpu.json`。复现实验应使用记录的最终配置。在项目目录中执行：

```powershell
.\.venv\Scripts\python.exe -B run_experiment.py all --root .. --out outputs --config experiment_config.json
```

依次分阶段运行可定位问题，也便于保留长时实验结果：

```powershell
.\.venv\Scripts\python.exe -B run_experiment.py audit --root .. --out outputs --config experiment_config.json
.\.venv\Scripts\python.exe -B run_experiment.py inspect --root .. --out outputs --config experiment_config.json
.\.venv\Scripts\python.exe -B run_experiment.py labels --root .. --out outputs --config experiment_config.json
.\.venv\Scripts\python.exe -B run_experiment.py sample --root .. --out outputs --config experiment_config.json
.\.venv\Scripts\python.exe -B run_experiment.py train --root .. --out outputs --config experiment_config.json
.\.venv\Scripts\python.exe -B run_experiment.py test --root .. --out outputs --config experiment_config.json
.\.venv\Scripts\python.exe -B run_experiment.py finish --root .. --out outputs --config experiment_config.json
.\.venv\Scripts\python.exe -B run_experiment.py report --root .. --out outputs --config experiment_config.json
```

`all` 自动依次完成 audit、inspect、labels、sample、train、test、finish。`inspect` 提供原始RGB颜色频次、异常颜色全幅直方图和可核验的解码依据，缓存绑定源文件与实现指纹。`finish` 会核对审计证据，并独立读取全部24幅预测重新复算指标，与在线累计混淆矩阵核对后生成原生分辨率局部图和最终报告。`report` 仅重建现有记录的报告，适合查看阶段进展。

完整实验、复核和报告完成后，生成不含原始数据与虚拟环境的交付包：

```powershell
.\.venv\Scripts\python.exe -B package_results.py
```

打包会校验38景共享标签、四组各216,000,000个有效测试像素、已保存预测的独立复核和报告生成时间；任何缺项都会拒绝把材料标记为完整交付。ZIP、来源清单和SHA256存于 `outputs/deliverables/` 及 `outputs/`。

`-B` 禁止生成 Python 字节码缓存，便于运行期间保持加载来源和源码核对一致。请以入口 `--help` 为准查看全部可选参数。测试阶段可能需要较长 CPU 时间，因为四组模型均在所有测试影像的全部有效像素上预测。不要将抽样分数、缩略图像素或单个示例块当成最终全幅测试分数。更改特征、划分、采样或训练配置后，应使用独立输出目录并重新运行相关阶段，避免与旧结果混用。

运行期间可在另一个终端只读查看已刷盘进度：`.\.venv\Scripts\python.exe -B status.py --out outputs`。该命令只报告像素覆盖与完成状态，不把中间精度当成最终结果。修改标签解码实现后，也应使用新输出目录重新审计。

## 数据、标签与共享划分

影像命名为 `top_potsdam_<行>_<列>_RGBIR.tif`，标签为相同编号的 `top_potsdam_<行>_<列>_label.tif`。数据发现校验配对完整性和重复编号，审计逐块遍历全部有效像素并检查尺寸、类型、掩膜、取值与类别分布。当前特征实现要求 uint8 四波段，固定通道为 R、G、B、NIR；语义顺序依据 ISPRS RGBIR 产品说明，结合本地元数据记录。

| 编号 | 类别 | 标签 RGB |
|---|---|---|
| 0 | 不透水面 | 255,255,255 |
| 1 | 建筑物 | 0,0,255 |
| 2 | 低矮植被 | 0,255,255 |
| 3 | 树木 | 0,255,0 |
| 4 | 汽车 | 255,255,0 |
| 5 | 背景/其他 | 255,0,0 |

红色背景是真实第六类。除以下已完成全幅审计的明确例外，未知的有效颜色报错，不能按背景吞掉。无效真值内部编码为 255，仅按共同有效掩膜排除。输出预测类号为 0～5，NoData 约定见预测文件元数据。标签无地理元数据时以编号及尺寸对齐；存在完整地理参考时进一步比较坐标变换和 CRS。

实际标签存在两项编码异常，不能直接拿原 RGB 值当类别号，也不能让各组员分别猜测颜色：

| 影像 | 全幅审计事实 | 本次固定处理 |
|---|---|---|
| 4_12 | 36,000,000 像素均非精确六色，24,850 种 RGB；最近官方六色最大欧氏距离 70.4415，第二近减最近距离最小 151.0918 | 仅此影像启用最近六色映射；逐像素要求最近距离≤80、次近减最近距离≥128，否则报错 |
| 6_7 | 六种标准色之外另有 RGB(252,255,0)，共 246,304 像素，距汽车黄为 3 | 仅添加该明确颜色别名到类别 4，其余颜色严格检查 |

其他 36 景使用严格标准调色板。诊断证据和预览在 `outputs/data/label_anomaly_analysis.json` 及同目录 PNG。本次最终协议保留全部 38 景；诊断文件中的早期保守建议不能代替最终 `split.json` 和解码规则。4_12 的处理是根据强分离的颜色编码恢复类别，并非人工重标注，尚无提供方对恢复结果的独立确认，应在论文局限中公开。所有原始 TIFF 保持不变，异常像素不因此删除。Transformer、自研网络必须直接使用同一导出 0～5 标签及解码协议。

优先复用已有统一划分。默认划分在未发现已有方案时建立，随机种子 `20261128`，以完整原始影像为单位约 70%/15%/15%；38 景时为 26/6/6。必须先划分影像，再在训练影像内抽样。跨集合原图不得交叉；测试集中不随机删除多数类，也不均衡采样。

将以下文件交给 Transformer 和自研网络组员原样使用：

- `outputs/data/split.json`：train、val、test 的原始影像编号及子集统计。
- `outputs/data/split_index.csv`：编号、子集、相对影像/标签路径及六类像素数。
- `outputs/data/split.sha256`：共享划分版本校验值。
- `outputs/data/protocol.json`：统一标签恢复规则、掩膜、评价口径及文件哈希。
- `outputs/data/labels_id/`：38 景全尺寸单通道 uint8 标签，编码 0～5，255 仅为共同无效位置。
- `svm_pipeline/metrics.py`：固定六类的统一评价函数。

导出标签包含显示用调色板，训练时应读取单通道索引，保持 0～5/255；不要对它执行 RGB、灰度亮度转换或除以255。示例：

```python
import numpy as np
import rasterio
with rasterio.open('outputs/data/labels_id/2_10.tif') as source:
    target = source.read(1).astype(np.int64)
assert np.isin(target, [0, 1, 2, 3, 4, 5, 255]).all()
```

原始影像同样建议用 Rasterio 的 `read([1, 2, 3, 4])` 读取 R/G/B/NIR，避免通用图像库的 BGR 或透明通道处理改变四波段含义。

已有划分文件使用 `--split path/to/shared_split.json` 导入，或在开始实验前使用相同 schema 的共享 `split.json`；若只有其他格式的划分，先转换并校验，不能静默另划。已有文件不满足三子集互斥或未完整覆盖实际配对影像时会报错。

共享标签导出与其他模型评价使用实际入口 `share_protocol.py`：

```powershell
.\.venv\Scripts\python.exe -B share_protocol.py export-labels --data-dir outputs/data
.\.venv\Scripts\python.exe -B share_protocol.py evaluate --data-dir outputs/data --pred-dir outputs/test/tiles --pattern '{id}/SVM-4.tif' --subset test --output-dir outputs/shared_evaluation/SVM-4
```

导出逐块解码原始标签，核对每景完整六类像素计数，保存 `.complete.json` 并生成共享协议，原始 TIFF 不修改。已有有效导出可复用。上例评价命令需要对应完整测试 TIFF 已生成；它会严格检查全尺寸、单通道整数类别、地理网格和全有效像素覆盖。其他模型把 `--pred-dir` 改为其预测目录，并按实际命名指定包含 `{id}` 的 `--pattern`，例如 `'{id}.tif'`；三模型均使用同一 `--data-dir`，不得以预测的 255/NoData 删除有效真值像素。

## 特征与计算预算

| 实验组 | 原始维数 | 特征 |
|---|---|---|
| SVM-1 | 4 | RGBIR |
| SVM-2 | 6 | RGBIR + NDVI + NDWI |
| SVM-3 | 22 | SVM-2 + 四波段 3×3/5×5 均值、标准差 |
| SVM-4 | 26 | SVM-3 + GLCM 对比度、同质性、能量、相关性 |

光谱除以固定 255；NDVI=(NIR−R)/(NIR+R)，NDWI=(G−NIR)/(G+NIR)，零分母定义为零。邻域统计在原始分辨率计算，外边界反射。GLCM 使用固定 16 级量化、全图坐标锚定的 32×32 非重叠单元、距离 1、水平/垂直两个方向；对称归一化矩阵属性先计算再方向平均，广播回单元像素。该方案为真实 GLCM 的粗空间采样，并非逐像素滑窗纹理，论文必须说明这一点。

训练样本数、各类配额、验证样本数、参数候选和并行预算由配置及日志记录。四组特征共享相同抽样坐标。SVC 的计算量随训练样本增长很快，kernel cache 是每个进程的内存预算，并行进程总量不能超过机器内存承受范围。完整影像预测采用分块及 halo，避免保存整幅 H×W×26 特征。当前基线不默认启用 PCA；新增 PCA 或特征选择必须在训练内 Pipeline 中拟合。

本次完整测试在冻结模型后采用 `prediction_jobs=6`、`inference_batch_size=1024`；训练交叉验证仍为 `jobs=4`。预测的实际设置、模型哈希和测试前锁定的 SVM-4 记录在 `outputs/test/test_protocol.json`，应优先用该文件解释推理配置，不从训练配置推断测试并发数。

`vectorized_svc` 推理直接读取已经由 sklearn.SVC 拟合的支持向量、系数、核参数及一对一投票规则，以 float64 向量计算重排计算顺序；不重新训练分类器、不近似核、不删除支持向量。接近决策边界的样本回退原生 SVC.predict。测试前每组 9,000 像素与原生预测对照均为零差异，运行中每个物理块再核对 64 像素；这些核对记录与基准不代替全幅评价，也不构成整体测试耗时的预先承诺。SVM-1/2 对块内完全相同的四波段 uint8 值去重计算后，按逆索引恢复全部像素；SVM-3/4 不去重，最终指标仍覆盖所有有效像素。

测试每完成 10 个物理块关闭并刷写预测 TIFF，再保存累计混淆矩阵和下一块编号；同一 `run_key` 可续算。调试阶段的局部性能剖析、被中断进程或不足完整影像的计数不作为最终指标，资源调整以实际日志和记录为准。

## 调参、选择与评价

训练使用 `SVC`，线性/RBF 核、C、gamma 的候选由配置记录，三折 `StratifiedGroupKFold` 使用原始影像编号作为 groups。标准化与零方差筛选放在 Pipeline 中，每折仅在训练折拟合。交叉验证评分固定六类 Macro-F1。各特征组先通过训练内 CV 选择超参数，再用相同留出验证样本确定最终特征组，保存选择规则和最终模型身份；测试结果不参与选择。

四组特征全幅测试是预先设定的消融报告，不能看完测试表后更改最终模型。SVM 与其他网络的训练预算可能不同，应公开像素抽样量；公平性的共同条件是原图划分、输入波段、标签、完整测试区域和指标定义。

评价以累计混淆矩阵为准，行是真值、列是预测。提供 OA、Kappa、每类 Precision/Recall/F1/IoU、Macro-F1、mIoU 和 6×6 计数矩阵。固定六类始终参与宏平均；分母为零置 0，并保存缺类和是否有定义的标志。`present_class_*` 仅是补充，不能代替六类结果。测试真值有效位置上的非法预测值会触发错误；不根据预测 NoData 缩小测试分母。

## 输出结构

```text
outputs/
  data/          影像审计、类别统计、统一划分及哈希
  training/      搜索明细、训练/验证汇总、已锁定的选择记录
  test/          各组及各影像完整测试指标、混淆矩阵
  figures/       原图/真值/预测/差异、混淆矩阵、类别指标及性能图
  report/
    SVM实验报告初稿.md
```

模型与预处理器作为完整 joblib Pipeline 保存，具体路径见 `outputs/training/summary.json` 的 `model_path`。抽样缓存、模型文件、预测栅格和日志的实际位置以运行记录为准。

`report` 子命令读取现有真实记录，重建八章结构的 Markdown 初稿；缺失阶段明确标为待运行，不自动补造指标。它不会重新训练或改变最终模型选择。可视化统计来源为 JSON/CSV，报告通过相对路径引用原图；移动报告时应一并保留 `figures`。SVC 没有 Epoch，不生成虚构 Loss 曲线。

## 检查与复现

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests -q
```

测试覆盖六类指标、非法编码与缺失类约定，以及特征数学定义和分块一致性等核心正确性。真实实验复现还需原始数据、相同划分/配置、依赖版本、抽样种子及模型选择记录；测试通过不能代替真实全幅运行。

断点恢复前检查配置与原始文件是否一致。审计缓存通过文件大小及修改时间识别原始文件变化，该指纹不是内容哈希；若怀疑内容变更，使用新的输出目录重审。保留日志中报错，不把失败实验写成已完成。

## 论文与附件依据

课程八章结构、模板说明、英文范文的适用边界及官方来源核对见 [docs/reference_notes.md](docs/reference_notes.md)。英文范文只供背景和写作组织参考。原数据不随代码包分发，数据来源和条款按 ISPRS 官方说明及使用者实际下载记录填写。

本项目交付 SVM 部分；小组最终报告还需整合 Transformer、自研网络、真实身份与分工、签名和第三方查重报告。不得将尚未完成的整组材料标记为已经完成。

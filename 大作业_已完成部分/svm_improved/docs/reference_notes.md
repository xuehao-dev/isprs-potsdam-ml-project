# 课程附件核对与权威资料说明

核对日期：2026-11-28。本文为实验设计依据，不是实验结果。用户当前委托仅包括 SVM 基线；附件对 Transformer、自研网络和整组提交的要求仅供接口与报告结构对齐，不自动扩展本次实施范围。

## 附件可用性与读取方式

三个源文件均存在，未改写。

| 附件 | 检查结果 |
|---|---|
| `e:\Users\李京\Desktop\研一\机器学习\题目\2. 研究生机器学习期末大作业-任务书.pdf` | 6 页，使用 pypdf 完整提取 |
| `e:\Users\李京\Desktop\研一\机器学习\题目\3. 研究生机器学习期末大作业-报告模板.doc` | 63,488 字节，OLE Word 97-2003 文档，使用 olefile 解析 piece table 提取正文 |
| `e:\Users\李京\Desktop\研一\机器学习\题目\4.2 英文范文-Classification_of_Very_High-Resolution_Remote_Sensing_Imagery_Using_a_Fully_Convolutional_N.pdf` | 14 页，使用 pypdf 完整提取 |

提取中间文件在 `../../tmp/references/`。Word COM 自动化因当前进程登录会话不可用而失败，已用只读二进制解析替代。未进行 Word 排版渲染，也未生成 DOCX/PDF 交付件；当前用户要求的 SVM 报告为 Markdown。

## 任务书中与 SVM 直接有关的要求

任务书第 1 至 5 页要求三模型共用同一数据集、训练/验证/测试划分和指标；固定随机种子，子集不可交叉，划分写入报告；数据是 RGBIR 四通道像素级六分类。编号与用户当前要求一致：0 不透水面，1 建筑物，2 低矮植被，3 树木，4 汽车，5 背景/其他。

SVM 需独立实现手工特征流水线，包含光谱、邻域均值/方差、GLCM 等；归一化、标准化、特征筛选，可选 PCA。必须使用 sklearn SVC，交叉验证搜索 kernel、C、gamma 并保留搜索记录、最优模型和日志。环境需记录软件版本与 CPU 等信息；需校验影像标签对齐、通道、标签取值和每类像素统计；报告应说明数据来源及版权。

独立测试集需给出 OA、Kappa、每类 F1/IoU、Macro-F1、mIoU、6×6 混淆矩阵和数学公式。可视化需包括真实影像、真值、模型预测、难分区域和错分分析，绘图代码独立可运行。课程要求的神经网络损失/迭代曲线不应套用到 SVC；SVM 使用交叉验证、超参数搜索和样本规模性能曲线。

任务书整体提交还要求全组报告 PDF、代码包、结果压缩包和第三方查重报告。当前 SVM Markdown 初稿只承担其中 SVM 材料，不能宣称已完成全组三模型论文、签名、查重或最终 PDF。模板与任务书的个别扣分分值不同，无需由实验代码推断或修改评分标准。

## 报告结构与格式

任务书第 6 页明确规定以下顺序：

1. 封面。
2. 评分表。
3. 原创性声明。
4. 组内分工情况说明。
5. 标题、作者、摘要。
6. `1 绪论`。
7. `2 相关理论（SVM、Transformer 分割、自研模块原理）`。
8. `3 数据集与预处理方案`。
9. `4 模型设计（SVM 设置、Transformer 基线、自研网络结构 + 结构图）`。
10. `5 实验设置与评价指标`。
11. `6 实验结果与可视化`。
12. `7 结果对比、误差分析`。
13. `8 总结与展望`。
14. 参考文献。
15. 附录 1：环境配置、核心代码片段。
16. 附录 2：第三方查重报告。

DOC 模板本身是封面、评分表、声明、分工页及字体/引用示范，并未另外指定上述八章的具体正文标题。因此 Markdown 初稿按任务书八章组织 SVM 内容；Transformer、自研网络等未由本次运行产生的结果必须留给小组整合，不能虚构。

模板的排版示意：论文标题一号黑体居中，通常不超过 25 个中文字且不用标点；作者信息小四黑体；摘要标题三号黑体、摘要正文小四宋体，约 200 字；一级标题三号黑体，二级标题小三黑体，三级标题四号黑体，正文小四宋体；西文 Times New Roman。参考文献按正文出现顺序编号并遵循 GB/T 7714-2015。Markdown 不承诺复现 DOC 的字号和分页，最终由小组排版。

## 英文范文的适用边界

论文：Hu H., Li Z., Li L., et al. Classification of Very High-Resolution Remote Sensing Imagery Using a Fully Convolutional Network With Global and Local Context Information Enhancements. IEEE Access, 2020, 8. DOI：[10.1109/ACCESS.2020.2964760](https://doi.org/10.1109/ACCESS.2020.2964760)。

范文结构为 Introduction、Methodology、Experiments（Dataset/Training/Metrics）、Results and Comparisons、Discussions、Conclusion。可借鉴其先说明方法、再列实验设置与指标、再通过定量表格和局部图像分析误差的写作逻辑。其 DenseNet/注意力模型与结果均非本次 SVC 实验，不可作为本次运行数值或模型权重来源；范文中的数据划分也不能替代当前小组共享划分。

## ISPRS 官方事实及使用时的注意点

ISPRS 官方 Potsdam 页面说明标准数据包含 38 个 6000×6000 图块，地面分辨率 5 cm，光谱为 8 bit，RGBIR 通道顺序为 R、G、B、IR；相邻图块没有缝隙。实际文件数量、编码、有效像素仍必须由本地检查确认，不能直接照搬页面数字。[ISPRS Potsdam 数据说明](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx)

官方语义标签颜色如下。RGB 映射的使用须以本地完整颜色统计确认，未知颜色不可静默映射为背景。[ISPRS 六类标签定义](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/semantic-labeling.aspx)

| 本实验编号 | 类别 | 官方 RGB |
|---|---|---|
| 0 | 不透水面 | 255,255,255 |
| 1 | 建筑物 | 0,0,255 |
| 2 | 低矮植被 | 0,255,255 |
| 3 | 树木 | 0,255,0 |
| 4 | 汽车 | 255,255,0 |
| 5 | 背景/其他 | 255,0,0 |

红色背景类包含水体等真实语义对象，属于本实验第六类。官方网页的历史排行榜部分不含背景，且涉及去边界标签；本次用户要求六类及全部有效像素，应使用小组统一的完整标签口径，不能直接套用历史排行榜算法。

Potsdam 单页保留了“部分标签未公开”的历史说明，但官方基准首页明确自 2018 年起全部参考数据开放。因此本地若有 38 张标签，并不违背当前官方公开状态。[ISPRS 基准首页 2018 更新](https://isprs.org/resources/datasets/benchmarks/UrbanSemLab/Default.aspx)

数据来源应署明 ISPRS Potsdam / 原始提供方，原始数据获得途径以使用者实际下载记录为准，不能编造。官方首页链接了使用条款文档；该链接当前抓取超时，因此本文不擅自断言数据具有某种开放许可证。最终整组论文应核对下载时条款，原始数据不放入本实验代码/成果包。[官方条款入口](https://isprs.org/resources/datasets/benchmarks/UrbanSemLab/Default.aspx)

## sklearn 官方依据

SVC 基于 libsvm，训练复杂度至少随样本数平方增长，多分类内部采用一对一策略。因此限制训练像素并记录支持向量数量、训练/预测耗时是合理的资源设计，仍必须使用真正 SVC。[SVC 官方文档](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)

StratifiedGroupKFold 尝试在保持类别比例时让组不重叠；按原始影像编号传入 groups，可防止同一影像的像素同时进入交叉验证训练折和验证折。每折训练数据中的标准化与特征筛选应通过 Pipeline 独立拟合。[StratifiedGroupKFold 官方文档](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)

网页核对日期为 2026-11-28；网页显示的当前 sklearn 版本不代表本机安装版本，实际环境版本应从运行环境记录读取。

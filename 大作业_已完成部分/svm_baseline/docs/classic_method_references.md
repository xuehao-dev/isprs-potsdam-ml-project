# SVM 与 GLCM 经典方法文献核验

核验日期：2026-11-28。以下仅为方法依据和书目信息，不引用原论文实验准确率，也不将其数值作为本次实验结果。

## 建议编号 7 支持向量机

**可直接使用的著录：**

[7] CORTES C, VAPNIK V. Support-vector networks[J]. Machine Learning, 1995, 20: 273-297. DOI: 10.1007/BF00994018.

作者为 Corinna Cortes、Vladimir Vapnik。Springer 官方页面确认标题、作者、1995 年 9 月、卷 20、页 273-297 与上述 DOI。[Springer 官方文章页](https://link.springer.com/article/10.1007/BF00994018)

**报告中的适用位置：**第 2 章介绍特征空间中的线性分类面、间隔思想及不可分训练数据的处理时引用。可表述为：支持向量机将输入映射到特征空间，在该空间建立分类决策面，并将方法扩展到非可分训练数据。该论文支持 SVM 方法原理；本实验的六类一对一实现、具体核函数参数接口、数值推理重排和运行预算仍应引用实际 sklearn 实现与本次记录，不能全部归因于此文。[Springer 官方摘要及书目信息](https://link.springer.com/article/10.1007/BF00994018)

## 建议编号 8 灰度共生纹理

**可直接使用的著录：**

[8] HARALICK R M, SHANMUGAM K, DINSTEIN I. Textural Features for Image Classification[J]. IEEE Transactions on Systems, Man, and Cybernetics, 1973, SMC-3(6): 610-621. DOI: 10.1109/TSMC.1973.4309314.

原文署名为 Robert M. Haralick、K. Shanmugam、Its'hak Dinstein。IEEE Xplore 的官方检索记录确认期刊、卷 SMC-3、期 6、1973 年 11 月、页 610-621 与上述 DOI；作者个人网站保存的经 IEEE 许可转载原文首页进一步确认作者及卷期页码。[IEEE 官方记录](https://ieeexplore.ieee.org/abstract/document/4309314/keywords)，[作者网站原文重印件](https://haralick.org/journals/TexturalFeaturesHaralickShanmugamDinstein.pdf)

**报告中的适用位置：**第 4 章介绍 GLCM 和纹理特征时引用。可表述为：灰度共生纹理通过统计给定空间关系下的灰度联合出现情况，描述影像的灰度空间依赖，并将这些统计量用于影像分类。当前实验选用四个属性；16 级量化、32×32 非重叠单元、两个方向平均、属性广播，以及 Energy 使用角二阶矩平方根的操作定义，均属于本次实现选择，应明确给出公式，不能声称这些具体设置是 1973 年论文规定的默认值。[作者网站原文重印件](https://haralick.org/journals/TexturalFeaturesHaralickShanmugamDinstein.pdf)

## 访问范围说明

Springer 官方页面已成功读取。IEEE `/document/4309314` 正文访问触发机器人验证，`/abstract/document/4309314/keywords` 的官方搜索索引可读取书目信息；作者网站的原文重印件用于交叉核对作者与卷期页码。未绕过访问控制，未依赖二手博客或参考文献聚合站来确定 DOI。

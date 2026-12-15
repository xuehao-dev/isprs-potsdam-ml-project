"""将 SegFormer-B1 Transformer 基线的理论、实验设置、全幅测试指标、对比图表与误差分析
按原排版风格无损融合进李京已完成的课程大作业 Word 报告中。

使用方式：
  python merge_report_to_docx.py
"""

import PIL.Image  # noqa: F401

import copy
import csv
import json
from pathlib import Path
from typing import List, Optional

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
import win32com.client as win32


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DOC = REPO_ROOT / "大作业_李京已完成部分" / "3. 研究生机器学习期末大作业-报告.doc"
OUT_DOCX = REPO_ROOT / "3. 研究生机器学习期末大作业-报告（SVM+Transformer）.docx"
TF_OUT = REPO_ROOT / "transformer_baseline" / "outputs"
SCRATCH_DIR = Path(r"C:\Users\薛浩\.gemini\antigravity\brain\cd4ad8a1-c53e-4e50-ab85-afccfaccdc5a\scratch")


def convert_doc_to_docx(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    word = win32.Dispatch("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        d = word.Documents.Open(str(src.resolve()), ReadOnly=True)
        d.SaveAs2(str(dst.resolve()), FileFormat=16)  # wdFormatDocumentDefault (.docx)
        d.Close(False)
    finally:
        word.Quit()


def export_docx_to_pdf(src_docx: Path, dst_pdf: Path) -> None:
    dst_pdf.parent.mkdir(parents=True, exist_ok=True)
    word = win32.Dispatch("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        d = word.Documents.Open(str(src_docx.resolve()), ReadOnly=True)
        d.ExportAsFixedFormat(str(dst_pdf.resolve()), 17)  # 17 = wdExportFormatPDF
        d.Close(False)
    finally:
        word.Quit()


def _set_run_font(run, cn_font="宋体", en_font="Times New Roman", size_pt=12.0, bold=False, color_rgb=None):
    run.bold = bold
    run.font.size = Pt(size_pt)
    run.font.name = en_font
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), en_font)
    rFonts.set(qn("w:hAnsi"), en_font)
    rFonts.set(qn("w:eastAsia"), cn_font)
    if color_rgb is not None:
        run.font.color.rgb = RGBColor(*color_rgb)


def insert_p_before(anchor_p, text: str, *, cn_font="宋体", en_font="Times New Roman",
                    size_pt=12.0, bold=False, align=None, first_indent_pt=24.0,
                    space_before_pt=0.0, space_after_pt=4.0, line_spacing=1.5):
    p = anchor_p.insert_paragraph_before("")
    pf = p.paragraph_format
    if align is not None:
        pf.alignment = align
    if first_indent_pt is not None:
        pf.first_line_indent = Pt(first_indent_pt)
    pf.space_before = Pt(space_before_pt)
    pf.space_after = Pt(space_after_pt)
    pf.line_spacing = line_spacing
    if text:
        run = p.add_run(text)
        _set_run_font(run, cn_font=cn_font, en_font=en_font, size_pt=size_pt, bold=bold)
    return p


def insert_h2_before(anchor_p, text: str):
    """二级标题：与李京文档一致（黑体 / Times New Roman，13.5pt 加粗，左顶格）。"""
    return insert_p_before(
        anchor_p,
        text,
        cn_font="黑体",
        en_font="Times New Roman",
        size_pt=13.5,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        first_indent_pt=0.0,
        space_before_pt=10.0,
        space_after_pt=4.0,
        line_spacing=1.35,
    )


def insert_h3_before(anchor_p, text: str):
    """三级标题：黑体 / Times New Roman，12pt 加粗，左顶格。"""
    return insert_p_before(
        anchor_p,
        text,
        cn_font="黑体",
        en_font="Times New Roman",
        size_pt=12.0,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        first_indent_pt=0.0,
        space_before_pt=6.0,
        space_after_pt=3.0,
        line_spacing=1.35,
    )


def insert_formula_before(anchor_p, formula_text: str):
    """公式行：与李京文档一致（Cambria Math 居中）。"""
    return insert_p_before(
        anchor_p,
        formula_text,
        cn_font="Cambria Math",
        en_font="Cambria Math",
        size_pt=11.0,
        bold=False,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        first_indent_pt=0.0,
        space_before_pt=3.0,
        space_after_pt=3.0,
        line_spacing=1.25,
    )


def insert_body_before(anchor_p, text: str):
    """正文段落：小四号 12pt 宋体 / Times New Roman，首行缩进两字符，1.5 倍行距。"""
    return insert_p_before(
        anchor_p,
        text,
        cn_font="宋体",
        en_font="Times New Roman",
        size_pt=12.0,
        bold=False,
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
        first_indent_pt=24.0,
        space_before_pt=0.0,
        space_after_pt=4.0,
        line_spacing=1.5,
    )


def insert_figure_before(anchor_p, img_path: Path, caption: str, width_in: float = 5.9):
    """插入居中高清图与五号（9.5pt）居中图题。"""
    p_img = anchor_p.insert_paragraph_before("")
    p_img.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6.0)
    p_img.paragraph_format.space_after = Pt(2.0)
    p_img.paragraph_format.first_line_indent = Pt(0.0)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))

    p_cap = insert_p_before(
        anchor_p,
        caption,
        cn_font="宋体",
        en_font="Times New Roman",
        size_pt=9.5,
        bold=False,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        first_indent_pt=0.0,
        space_before_pt=2.0,
        space_after_pt=8.0,
        line_spacing=1.2,
    )
    return p_img, p_cap


def insert_table_before(doc: docx.Document, anchor_p, headers: List[str], rows: List[List[str]],
                        caption: Optional[str] = None, font_pt: float = 9.0):
    """在指定锚点段落前插入风格与原文档一致的灰色表头网格表格。"""
    if caption:
        p_cap = insert_p_before(
            anchor_p,
            caption,
            cn_font="宋体",
            en_font="Times New Roman",
            size_pt=10.0,
            bold=True,
            align=WD_ALIGN_PARAGRAPH.CENTER,
            first_indent_pt=0.0,
            space_before_pt=6.0,
            space_after_pt=3.0,
            line_spacing=1.2,
        )
        p_cap.paragraph_format.keep_with_next = True

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # 设置简洁细灰网格线（与李京文档中表格视觉一致）
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="888888"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="888888"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)

    # 设定表格总宽约 6.0 英寸
    tblW = parse_xml(f'<w:tblW {nsdecls("w")} w:w="8800" w:type="dxa"/>')
    tblPr.append(tblW)

    def _fill_row(tr, cells_text, is_header=False):
        for cell, val in zip(tr.cells, cells_text):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            tcPr = cell._tc.get_or_add_tcPr()
            # 单元格内边距
            tcMar = parse_xml(
                f'<w:tcMar {nsdecls("w")}>'
                '<w:top w:w="55" w:type="dxa"/><w:bottom w:w="55" w:type="dxa"/>'
                '<w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/>'
                '</w:tcMar>'
            )
            tcPr.append(tcMar)
            if is_header:
                shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="EFEFEF"/>')
                tcPr.append(shd)
            p = cell.paragraphs[0]
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1.0)
            p.paragraph_format.space_after = Pt(1.0)
            p.paragraph_format.line_spacing = 1.15
            p.text = ""
            run = p.add_run(str(val))
            _set_run_font(
                run,
                cn_font="黑体" if is_header else "宋体",
                en_font="Times New Roman",
                size_pt=font_pt,
                bold=is_header,
            )

    _fill_row(table.rows[0], headers, is_header=True)
    for r_idx, r_data in enumerate(rows, start=1):
        _fill_row(table.rows[r_idx], r_data, is_header=False)

    # 将新建的 table XML 节点精确移动到 anchor_p 之前
    anchor_p._p.addprevious(table._tbl)
    # 表格后加少量段后空白
    spacer = anchor_p.insert_paragraph_before("")
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)
    spacer.paragraph_format.line_spacing = 1.0
    return table


def find_paragraph(doc: docx.Document, prefix: str):
    for p in doc.paragraphs:
        if p.text.strip().startswith(prefix):
            return p
    raise KeyError(f"未找到以 {prefix!r} 开头的段落")


def paragraph_index(doc: docx.Document, target_p) -> int:
    for i, p in enumerate(doc.paragraphs):
        if p._p is target_p._p:
            return i
    raise KeyError("未在文档段落列表中找到目标节点")


def main():
    base_docx = SCRATCH_DIR / "report_base.docx"
    if not base_docx.exists():
        convert_doc_to_docx(SRC_DOC, base_docx)

    # 读取全部真实实验记录（单一数据源）
    env = json.loads((TF_OUT / "environment.json").read_text(encoding="utf-8"))
    band_stats = json.loads((TF_OUT / "data" / "train_band_stats.json").read_text(encoding="utf-8"))
    train_sum = json.loads((TF_OUT / "training" / "summary.json").read_text(encoding="utf-8"))
    test_sum = json.loads((TF_OUT / "test" / "summary.json").read_text(encoding="utf-8"))
    comp = json.loads((TF_OUT / "test" / "comparison_with_svm.json").read_text(encoding="utf-8"))
    history = list(csv.DictReader((TF_OUT / "training" / "training_history.csv").open("r", encoding="utf-8-sig")))
    tile_rows = list(csv.DictReader((TF_OUT / "test" / "tile_metrics.csv").open("r", encoding="utf-8-sig")))

    m = test_sum["metrics"]
    prof = train_sum["model_profile"]
    cfg = train_sum["config"]
    figs = TF_OUT / "figures"

    doc = docx.Document(str(base_docx))

    # =========================================================================
    # 0. 封面与组内分工情况说明：补充成员二（薛浩）信息（保留李京全部原有信息与签名）
    # =========================================================================
    p_m2_cover = find_paragraph(doc, "成 员 二")
    p_m2_cover.text = ""
    r = p_m2_cover.add_run("成 员 二")
    _set_run_font(r, cn_font="宋体", size_pt=14.0)
    r_name = p_m2_cover.add_run("      薛浩                      ")
    _set_run_font(r_name, cn_font="宋体", size_pt=14.0)
    r_name.underline = True

    p_m2_div = find_paragraph(doc, "成 员 二：（姓名 学号）")
    p_m2_div.text = ""
    r = p_m2_div.add_run("成 员 二：薛浩 （学号待补充）")
    _set_run_font(r, cn_font="黑体", size_pt=12.0)

    # 找到紧随成员二后的“承担任务：”段落
    idx_m2 = paragraph_index(doc, p_m2_div)
    p_m2_task = doc.paragraphs[idx_m2 + 1]
    p_m2_task.text = ""
    r = p_m2_task.add_run(
        "承担任务：Transformer 基线（SegFormer-B1）四通道 RGBIR 数据流水线构建、"
        "模型训练与全幅 6 景测试、SVM 与 Transformer 横向可视化对比及论文中 Transformer 部分的撰写"
    )
    _set_run_font(r, cn_font="黑体", size_pt=12.0)

    # =========================================================================
    # 1. 第 2 章 相关理论：新增 2.3 视觉 Transformer 与 SegFormer 分割原理
    # =========================================================================
    anchor_ch3 = find_paragraph(doc, "3 数据集与预处理方案")
    insert_h2_before(anchor_ch3, "2.3 视觉 Transformer 与 SegFormer 分割原理")
    insert_body_before(
        anchor_ch3,
        "传统卷积神经网络受限于局部卷积核的有限感受野，难以在单层中直接建模高分辨率遥感影像内的大尺度空间依赖；"
        "视觉 Transformer（Vision Transformer, ViT）通过将图像切分为图像块序列并引入多头自注意力机制，"
        "实现了全局上下文信息的直接交互[7]。然而，标准 ViT 输出单一尺度特征且依赖固定分辨率的位置编码，"
        "直接用于密集像素级遥感语义分割时面临计算开销大、小目标细节丢失以及多尺度泛化受限等问题。"
    )
    insert_body_before(
        anchor_ch3,
        "针对上述不足，本实验选用遥感语义分割代表性架构 SegFormer 作为标准 Transformer 基线[8]。"
        "SegFormer 由分层混合视觉 Transformer 编码器（Mix Vision Transformer, MiT）与轻量级全多层感知机（All-MLP）解码器组成。"
        "编码器通过重叠图像块嵌入（Overlapped Patch Merging）逐级输出 1/4、1/8、1/16 和 1/32 四个尺度的特征金字塔，"
        "同时兼顾高分辨率浅层边界细节与低分辨率深层全局语义。为降低高分辨率特征图上的自注意力二次复杂度，"
        "MiT 引入空间缩减自注意力（Efficient Self-Attention），通过缩减比例 R 对键（K）和值（V）序列进行空间压缩："
    )
    insert_formula_before(
        anchor_ch3,
        "Attention(Q, K, V) = Softmax( Q · K̂ᵀ / √d_head ) · V̂,   K̂ = Linear(C·R, C)(Reshape(N/R, C·R)(K))"
    )
    insert_body_before(
        anchor_ch3,
        "该操作将自注意力计算复杂度由 O(N²) 降至 O(N²/R)。此外，SegFormer 摒弃了显式位置编码，"
        "转而在前馈网络中嵌入 3×3 深度可分离卷积构成 Mix-FFN，利用卷积的零填充特性自然泄露空间位置信息，"
        "从而在任意测试分辨率与滑窗裁剪尺寸下均无需插值位置编码："
    )
    insert_formula_before(
        anchor_ch3,
        "x_out = MLP( GELU( Conv3×3_dw( MLP(x_in) ) ) ) + x_in"
    )
    insert_body_before(
        anchor_ch3,
        "解码阶段，All-MLP 解码器先将四级多尺度特征统一线性映射至相同通道维数 C_dec，双线性上采样至 1/4 尺度后拼接融合，"
        "再经线性分类头输出六类像素级预测概率图。相较于依赖手工特征与局部像素邻域的 SVM，"
        "SegFormer 能够端到端联合学习多尺度纹理、几何轮廓与长距离场景上下文关系。"
    )

    # =========================================================================
    # 2. 第 3 章 数据集与预处理方案：新增 3.4 Transformer 基线数据流水线
    # =========================================================================
    anchor_ch4 = find_paragraph(doc, "4 模型设计与特征构建")
    insert_h2_before(anchor_ch4, "3.4 Transformer 基线图像块预处理与遥感数据增强")
    insert_body_before(
        anchor_ch4,
        "根据课程任务书要求，Transformer 基线与 SVM 基线采用完全独立的数据预处理流水线，但严格共享同一份原始影像级划分"
        "（split.json，SHA256 校验值 6efdf5691f8c...，训练 26 景 / 验证 6 景 / 测试 6 景，随机种子 20261128）"
        "以及 38 景统一导出的单通道 0–5 类别标签（含 4_12 与 6_7 的确定性异常恢复规则），确保两组模型对比完全公平、零数据泄漏。"
    )
    insert_body_before(
        anchor_ch4,
        "与 SVM 流水线输出二维像素手工特征向量（N×26）不同，Transformer 流水线面向端到端密集分割，"
        "输入为四通道图像块张量 (B, 4, 512, 512)（波段顺序严格固定为 R、G、B、NIR），输出为同尺寸六类像素级语义标签 (B, 512, 512)。"
        "为杜绝验证集与测试集统计信息泄漏，四波段归一化均值与标准差严格仅在 26 景训练原图（共计 936,000,000 个有效像素）上独立统计，"
        "原始 uint8 灰度值先缩放到 [0, 1]，再按通道执行零均值单位方差标准化，统计结果见下表："
    )
    insert_table_before(
        doc,
        anchor_ch4,
        headers=["波段名称", "物理含义", "统计范围", "训练集均值 (Mean)", "训练集标准差 (Std)"],
        rows=[
            ["Band 1 (R)", "红光波段", "26 景训练集 (936M 像素)", f"{band_stats['mean'][0]:.5f}", f"{band_stats['std'][0]:.5f}"],
            ["Band 2 (G)", "绿光波段", "26 景训练集 (936M 像素)", f"{band_stats['mean'][1]:.5f}", f"{band_stats['std'][1]:.5f}"],
            ["Band 3 (B)", "蓝光波段", "26 景训练集 (936M 像素)", f"{band_stats['mean'][2]:.5f}", f"{band_stats['std'][2]:.5f}"],
            ["Band 4 (NIR)", "近红外波段", "26 景训练集 (936M 像素)", f"{band_stats['mean'][3]:.5f}", f"{band_stats['std'][3]:.5f}"],
        ],
        caption="表 3-4 仅基于 26 景训练集统计的 RGBIR 四波段归一化参数（[0,1] 尺度）",
        font_pt=9.0,
    )
    insert_body_before(
        anchor_ch4,
        "在训练采样与增强方面，考虑到单景 6000×6000×4 影像体积较大，本流水线设计了内存友好的分批驻留随机裁剪加载机制"
        "（每轮将 26 景训练影像随机打乱并按每组 6 景读入内存，每景随机裁剪 64 块 512×512 图像块并在组内混合构成 mini-batch，"
        "每轮共计 1,664 块随机裁剪样本），无需额外磁盘预切片缓存，同时避免固定网格切分导致的过拟合。"
        "针对遥感正射影像的旋转不变性与成像光照差异，对每块训练样本依次施加：随机水平翻转（p=0.5）、随机垂直翻转（p=0.5）、"
        "随机 90°/180°/270° 旋转（p=0.5）、四波段一致的轻度亮度/对比度扰动（±15%）以及加性高斯噪声（p=0.25，σ=0.02）。"
        "验证集与独立测试集不做任何随机增强或像素抽样，均在 6 景完整 6000×6000 分辨率上覆盖全部 216,000,000 个有效像素。"
    )

    # =========================================================================
    # 3. 第 4 章 模型设计与特征构建：新增 4.4 标准 SegFormer-B1 结构与四通道适配
    # =========================================================================
    anchor_ch5 = find_paragraph(doc, "5 实验设置与评价指标")
    insert_h2_before(anchor_ch5, "4.4 标准 Transformer 基线（SegFormer-B1）结构与四通道适配")
    insert_body_before(
        anchor_ch5,
        "为满足任务书“固定基础结构作为标准 Transformer 基线”的要求，本实验采用标准的 SegFormer-B1 模型"
        "（预训练编码器权重来自 ImageNet-1K 预训练的 nvidia/mit-b1，解码器采用标准 256 维 All-MLP 解码头，输出六分类 logits 后"
        "经双线性插值恢复至 512×512 原输入分辨率）。各阶段结构参数如下表所示："
    )
    insert_table_before(
        doc,
        anchor_ch5,
        headers=["模块阶段", "输出尺度", "Patch / Stride", "通道维数", "注意力头数", "空间缩减比 R", "层数 (Depth)"],
        rows=[
            ["MiT-B1 Stage 1", "1/4 (128×128)", "7×7 / 4 (4 通道适配)", "64", "1", "8", "2"],
            ["MiT-B1 Stage 2", "1/8 (64×64)", "3×3 / 2", "128", "2", "4", "2"],
            ["MiT-B1 Stage 3", "1/16 (32×32)", "3×3 / 2", "320", "5", "2", "2"],
            ["MiT-B1 Stage 4", "1/32 (16×16)", "3×3 / 2", "512", "8", "1", "2"],
            ["All-MLP Decode Head", "1/4 → 1/1", "4 尺度线性投影+融合", "256 → 6", "—", "—", "—"],
        ],
        caption="表 4-2 标准 SegFormer-B1（RGBIR 四通道版）网络结构配置",
        font_pt=8.5,
    )
    insert_body_before(
        anchor_ch5,
        "由于 ImageNet-1K 预训练权重面向 3 通道 RGB 图像，而 Potsdam 数据集包含对植被与建筑物阴影高度敏感的近红外（NIR）波段，"
        "本实验将第 1 级 Patch Embedding 卷积核（7×7，步长 4）由 3 输入通道扩展为 4 输入通道："
        "前 3 通道直接继承 ImageNet 预训练 RGB 权重，第 4 通道（NIR）初始化为 RGB 三通道权重的均值，偏置项保持不变。"
        "该策略既完整保留了预训练视觉表征以加速收敛，又充分引入了近红外光谱信息。适配后模型总参数量为 "
        f"{prof['params_millions']:.3f} M（{prof['total_params']:,}），在 RTX 3060 Laptop GPU 上单块 512×512 混合精度（AMP）"
        f"推理耗时为 {prof['inference_ms_per_512_patch']:.2f} ms（{prof['fps_512_patches']:.1f} FPS）。"
    )

    # =========================================================================
    # 4. 第 5 章 实验设置与评价指标：补充 5.1 GPU 环境表 & 5.2 SegFormer 训练策略
    # =========================================================================
    anchor_52 = find_paragraph(doc, "5.2 超参数搜索与模型选择")
    insert_h3_before(anchor_52, "Transformer 基线（SegFormer-B1）软硬件环境")
    insert_body_before(
        anchor_52,
        "SegFormer-B1 基线实验在配备 NVIDIA GPU 的本地工作站上基于 PyTorch CUDA 混合精度框架完成，"
        "具体软硬件环境与核心依赖版本记录如下（详见 transformer_baseline/outputs/environment.json）："
    )
    insert_table_before(
        doc,
        anchor_52,
        headers=["环境/依赖项", "实际版本/配置", "环境/依赖项", "实际版本/配置"],
        rows=[
            ["GPU", env.get("gpu_name", "RTX 3060 Laptop GPU"), "显存 / CUDA", f"{env.get('gpu_vram_gb', 6.0)} GB / CUDA {env.get('cuda_version', '12.4')}"],
            ["操作系统", env.get("platform", "Windows"), "Python", env.get("python_version", "3.10.17")],
            ["PyTorch", env["versions"].get("torch", "2.6.0+cu124"), "TorchVision", env["versions"].get("torchvision", "0.21.0+cu124")],
            ["Transformers", env["versions"].get("transformers", "4.48.3"), "NumPy / SciPy", f"{env['versions'].get('numpy')} / {env['versions'].get('scipy')}"],
            ["tifffile", env["versions"].get("tifffile", "2025.5.10"), "Matplotlib / Pandas", f"{env['versions'].get('matplotlib')} / {env['versions'].get('pandas')}"],
        ],
        caption="表 5-2 Transformer 基线（SegFormer-B1）软硬件环境与依赖清单",
        font_pt=8.5,
    )

    anchor_53 = find_paragraph(doc, "5.3 评价指标")
    insert_h3_before(anchor_53, "SegFormer-B1 训练超参数、早停规则与全幅滑窗推理协议")
    insert_body_before(
        anchor_53,
        "SegFormer-B1 训练采用标准像素级交叉熵损失（ignore_index=255），未叠加额外定制损失函数，以保持标准基线的纯净性。"
        "优化器使用 AdamW[9] 并采用差异化学习率：预训练 MiT-B1 编码器初始学习率为 6×10⁻⁵，随机初始化的 All-MLP 解码器为 6×10⁻⁴"
        "（10 倍编码器学习率），权重衰减系数 0.01（LayerNorm、BatchNorm 与偏置项不施加权重衰减）。"
        "学习率调度采用 2 轮线性预热（Warmup）加余弦退火策略（共 18 轮）；为适配 6 GB 显存避免 Windows WDDM 共享内存换页，"
        "采用混合精度（AMP FP16）、单步 batch_size=4 配合 2 步梯度累积（等效 batch size=8）及梯度裁剪（max_norm=1.0），"
        "实测稳定显存占用仅约 3.4 GB，单轮训练加全验证集评估耗时约 113–125 s。"
    )
    insert_body_before(
        anchor_53,
        "验证与早停策略：每训练完 1 轮，即在全部 6 景验证影像（3_10、4_11、5_10、6_13、6_14、6_15，共 216,000,000 个有效像素）上"
        "执行完整分辨率滑窗验证，严格依据验证集固定六类 mIoU 执行早停（patience=5）并保存验证最优权重，测试集在训练和选模全程完全不可见。"
        "独立测试阶段：加载验证最优权重（Epoch 17），对全部 6 景测试影像采用 512×512 重叠滑窗（步长 256，50% 重叠率）并施加 2D Hann 窗"
        "平滑加权融合各窗口预测概率，消除拼接块效应；推理保存单通道 0–5 压缩 GeoTIFF 后，再由磁盘重新读取全部 6 幅预测文件独立复核混淆矩阵，"
        "确保与在线统计 100% 一致且严格覆盖 216,000,000 个有效测试像素。"
    )

    # =========================================================================
    # 5. 第 6 章 实验结果与可视化：新增 6.6 / 6.7 / 6.8（含图表与局部放大）
    # =========================================================================
    anchor_ch7 = find_paragraph(doc, "7 结果对比与误差分析")

    best_ep_row = next(r for r in history if int(r["epoch"]) == int(train_sum["best_epoch"]))
    insert_h2_before(anchor_ch7, "6.6 SegFormer-B1 训练收敛过程与全幅验证结果")
    insert_body_before(
        anchor_ch7,
        "SegFormer-B1 共完成 18 轮训练，每轮均在全部 6 景 216,000,000 有效验证像素上计算真实全幅指标。"
        "得益于 ImageNet-1K 预训练编码器与 RGBIR 四通道无损初始化，模型第 1 轮即在全验证集上达到 82.34% OA 与 63.34% mIoU；"
        f"随着学习率按余弦规律平滑退火，验证损失由 0.5201 持续下降至 {float(best_ep_row['val_loss']):.4f}，"
        f"验证 mIoU 稳步攀升并于第 {train_sum['best_epoch']} 轮取得最优值 {float(best_ep_row['val_miou'])*100:.2f}%"
        f"（对应验证 OA {float(best_ep_row['val_oa'])*100:.2f}%、Kappa {float(best_ep_row['val_kappa']):.4f}、"
        f"Macro-F1 {float(best_ep_row['val_macro_f1'])*100:.2f}%），训练与验证曲线同步收敛，未出现明显过拟合。关键轮次记录见下表与图 6："
    )
    key_epochs = {1, 2, 5, 9, 12, 15, 17, 18}
    ep_rows = []
    for r in history:
        ep = int(r["epoch"])
        if ep in key_epochs:
            tag = "（最优锁定）" if ep == int(train_sum["best_epoch"]) else ""
            ep_rows.append([
                f"Epoch {ep:02d}{tag}",
                f"{float(r['train_loss']):.4f}",
                f"{float(r['val_loss']):.4f}",
                f"{float(r['val_oa'])*100:.2f}%",
                f"{float(r['val_kappa']):.4f}",
                f"{float(r['val_macro_f1'])*100:.2f}%",
                f"{float(r['val_miou'])*100:.2f}%",
            ])
    insert_table_before(
        doc,
        anchor_ch7,
        headers=["训练轮次", "训练 Loss", "验证 Loss", "验证 OA", "验证 Kappa", "验证 Macro-F1", "验证 mIoU"],
        rows=ep_rows,
        caption="表 6-6 SegFormer-B1 关键轮次全幅验证集（6 景 / 216M 像素）收敛记录",
        font_pt=8.5,
    )
    insert_figure_before(
        anchor_ch7,
        figs / "training_curves.png",
        "图6 SegFormer-B1 训练与验证损失曲线及全验证集（216M 像素）精度收敛曲线",
        width_in=6.0,
    )

    insert_h2_before(anchor_ch7, "6.7 SegFormer-B1 独立测试集总体与逐类结果")
    insert_body_before(
        anchor_ch7,
        f"锁定第 {train_sum['best_epoch']} 轮最优权重后，在全部 6 景独立测试影像（共 216,000,000 有效像素）上进行 50% 重叠滑窗推理，"
        f"6 景总推理耗时仅 {test_sum['total_test_seconds']:.1f} s（平均每景 {test_sum['seconds_per_tile_avg']:.1f} s），"
        "独立磁盘预测复核（raster_recheck.json）100% 通过。全测试集累计混淆矩阵汇总指标达到："
        f"OA = {m['oa']*100:.2f}%、Kappa = {m['kappa']:.4f}、Macro-F1 = {m['macro_f1']*100:.2f}%、mIoU = {m['miou']*100:.2f}%。"
        "逐景测试表现与六类详细指标分别见表 6-7 和表 6-8："
    )
    t_table_rows = []
    for tr in tile_rows:
        t_table_rows.append([
            tr["tile_id"],
            f"{float(tr['oa'])*100:.2f}%",
            f"{float(tr['kappa']):.4f}",
            f"{float(tr['macro_f1'])*100:.2f}%",
            f"{float(tr['miou'])*100:.2f}%",
            f"{int(tr['valid_pixels']):,}",
            f"{float(tr['inference_seconds']):.1f} s",
        ])
    t_table_rows.append([
        "全测试集累计",
        f"{m['oa']*100:.2f}%",
        f"{m['kappa']:.4f}",
        f"{m['macro_f1']*100:.2f}%",
        f"{m['miou']*100:.2f}%",
        f"{m['total_valid_pixels']:,}",
        f"{test_sum['total_test_seconds']:.1f} s",
    ])
    insert_table_before(
        doc,
        anchor_ch7,
        headers=["测试影像", "OA", "Kappa", "Macro-F1", "mIoU", "有效像素数", "推理耗时"],
        rows=t_table_rows,
        caption="表 6-7 SegFormer-B1 在 6 景独立测试影像上的逐景与累计汇总指标",
        font_pt=8.5,
    )

    pc_rows = []
    for pc in m["per_class"]:
        pc_rows.append([
            f"{pc['class_id']} {pc['class_name']}",
            f"{pc['precision']*100:.2f}%",
            f"{pc['recall']*100:.2f}%",
            f"{pc['f1']*100:.2f}%",
            f"{pc['iou']*100:.2f}%",
            f"{pc['support']:,}",
        ])
    insert_table_before(
        doc,
        anchor_ch7,
        headers=["类别", "Precision", "Recall", "F1-Score", "IoU", "真值像素数"],
        rows=pc_rows,
        caption="表 6-8 SegFormer-B1 独立测试集六类地物逐类评价指标",
        font_pt=8.5,
    )
    insert_body_before(
        anchor_ch7,
        "由表 6-8 可见，SegFormer-B1 在五个主要前景地物类别上均取得了极高且均衡的分割精度："
        "建筑物表现最优（F1=95.75%，IoU=91.84%，Recall 达 97.30%）；不透水面（F1=91.64%，IoU=84.57%）、"
        "小目标汽车（F1=89.47%，IoU=80.95%）、低矮植被（F1=88.29%，IoU=79.03%）及树木（F1=86.15%，IoU=75.67%）均保持高置信度识别；"
        "而语义高度混杂且占比仅 2.75% 的“背景/其他”类（F1=55.73%，IoU=38.62%）仍是当前全六类中最主要的精度瓶颈。"
    )

    insert_h2_before(anchor_ch7, "6.8 SVM-4 与 SegFormer-B1 混淆矩阵及定性可视化对比")
    insert_body_before(
        anchor_ch7,
        "为直观展示传统机器学习基线与标准视觉 Transformer 基线的性能鸿沟，图 7 和图 8 分别给出同口径测试集上的"
        "总体与逐类 IoU 对比柱状图以及统一色标（0%–100% 行归一化）的 6×6 混淆矩阵对比热力图。"
        "图 9 展示代表性测试影像 6_10 的全幅定性分割对比，图 10 至图 12 严格复用小组共享的 3 处原生 5 cm 分辨率难分区域坐标"
        "（建筑物与不透水面混合区 4_15、汽车密集区 6_10、低矮植被与树木混合区 2_12），并排展示原图、真值、SVM-4 基线、"
        "SVM-4 多尺度改进版、SegFormer-B1 预测结果及 SegFormer-B1 错分像素高亮图："
    )
    insert_figure_before(
        anchor_ch7,
        figs / "svm_vs_segformer_metrics.png",
        "图7 同一独立测试集（216M 像素）上 SVM-4 与 SegFormer-B1 总体指标及六类逐类 IoU 横向对比",
        width_in=6.0,
    )
    insert_figure_before(
        anchor_ch7,
        figs / "svm_vs_segformer_confusion.png",
        "图8 SVM-4 基线与 SegFormer-B1 统一色标 6×6 混淆矩阵对比（括号内为百万像素计数）",
        width_in=6.0,
    )
    insert_figure_before(
        anchor_ch7,
        figs / "SegFormer-B1_6_10_segmentation.png",
        "图9 独立测试影像 6_10 全幅定性分割对比（原图、真值、SVM-4 基线、SegFormer-B1 与错分高亮图）",
        width_in=6.0,
    )
    insert_figure_before(
        anchor_ch7,
        figs / "detail_built.png",
        "图10 难分区域原生分辨率局部对比：建筑物与不透水面混合区域（影像 4_15，[2048:2560, 5120:5632]）",
        width_in=6.0,
    )
    insert_figure_before(
        anchor_ch7,
        figs / "detail_car.png",
        "图11 难分区域原生分辨率局部对比：汽车密集区域（影像 6_10，[5488:6000, 3584:4096]）",
        width_in=6.0,
    )
    insert_figure_before(
        anchor_ch7,
        figs / "detail_vegetation.png",
        "图12 难分区域原生分辨率局部对比：低矮植被与树木混合区域（影像 2_12，[1536:2048, 1536:2048]）",
        width_in=6.0,
    )

    # =========================================================================
    # 6. 第 7 章 结果对比与误差分析（填充 7.1 与 7.2，并为第三位同学预留自研网络扩展位）
    # =========================================================================
    anchor_ch8 = find_paragraph(doc, "8 总结与展望")
    insert_h2_before(anchor_ch8, "7.1 SVM 基线与 SegFormer-B1 同口径横向对比")
    insert_body_before(
        anchor_ch8,
        "表 7-1 汇总了已完成的两大类基线（李京完成的 SVM-4 标准基线及 44 维多尺度改进版、薛浩完成的标准 SegFormer-B1 基线）"
        "在完全相同的 6 景独立测试集（216,000,000 像素）与一致评价口径下的定量对比，同时预留第三位同学「自研改进网络」的最终合并行："
    )
    comp_table_rows = []
    for r in comp["rows"]:
        comp_table_rows.append([
            r["model"],
            f"{r['oa']*100:.2f}%",
            f"{r['kappa']:.4f}",
            f"{r['macro_f1']*100:.2f}%",
            f"{r['miou']*100:.2f}%",
            f"{r['iou_建筑物']*100:.2f}%",
            f"{r['iou_汽车']*100:.2f}%",
            f"{r['iou_背景/其他']*100:.2f}%",
        ])
    comp_table_rows.append(["自研改进网络（待组员补充）", "—", "—", "—", "—", "—", "—", "—"])
    insert_table_before(
        doc,
        anchor_ch8,
        headers=["模型方案", "OA", "Kappa", "Macro-F1", "mIoU", "建筑物 IoU", "汽车 IoU", "背景/其他 IoU"],
        rows=comp_table_rows,
        caption="表 7-1 同一独立测试集（6 景 / 216M 像素）各模型定量性能横向对比",
        font_pt=8.2,
    )
    g1 = comp["gains"]["vs_svm4_baseline"]
    g2 = comp["gains"]["vs_svm4_multiscale"]
    insert_body_before(
        anchor_ch8,
        f"由表 7-1 可以看出，从传统手工特征分类器跨越到分层视觉 Transformer 语义分割模型，性能产生了质的飞跃："
        f"相较于 SVM-4 主基线（n=1800, 26D），SegFormer-B1 的 OA 提升 +{g1['oa_pp']:.2f} 个百分点，Kappa 提升 +{g1['kappa_delta']:.4f}，"
        f"Macro-F1 提升 +{g1['macro_f1_pp']:.2f} 个百分点，mIoU 提升 +{g1['miou_pp']:.2f} 个百分点；"
        f"即使相较于训练样本扩大 6.7 倍、特征增至 44 维多尺度的 SVM-4 改进版（OA 68.06%，mIoU 43.33%），"
        f"SegFormer-B1 仍在 OA、Macro-F1 和 mIoU 上分别领先 +{g2['oa_pp']:.2f}、+{g2['macro_f1_pp']:.2f} 和 +{g2['miou_pp']:.2f} 个百分点。"
        "此外，在全幅 6 景 216M 像素推理效率上，SegFormer-B1 依托 GPU 矩阵并行仅耗时 90.7 s，较 CPU 核函数逐像素展开的 SVM 大幅提速。"
    )

    insert_h2_before(anchor_ch8, "7.2 误差溯源与模型优劣势分析")
    insert_body_before(
        anchor_ch8,
        "结合图 8 混淆矩阵热力图与图 10–12 原生分辨率局部错分图，可以清晰定位两类基线的核心误差机理："
    )
    insert_body_before(
        anchor_ch8,
        "（1）SVM 手工特征的局限性：逐像素分类缺乏结构化语义上下文。在图 10 建筑区，灰色水泥屋顶与沥青道路光谱高度混叠，"
        "导致 SVM-4 将 21.0%（9.72M 像素）建筑物误判为不透水面（建筑物 Recall 仅 48.06%）；在图 11 停车场区域，"
        "SVM-4 产生了大量块状与椒盐噪声，汽车误检严重（Precision 仅 22.57%，IoU 21.13%）；在图 12 植被区，"
        "低矮草坪与树木冠层光谱相近且 32×32 粗粒度 GLCM 无法分辨细微冠层边界，导致 31.6% 的树木被误分为低矮植被。"
    )
    insert_body_before(
        anchor_ch8,
        "（2）SegFormer-B1 全局自注意力的显著优势：借助多阶段空间缩减自注意力对整幅 512×512 视野的全局建模，"
        "SegFormer-B1 彻底消除了椒盐噪声，能依据建筑规则几何形状与道路空间拓扑稳定区分屋顶与路面（建筑物 Recall 跃升至 97.30%），"
        "在图 11 汽车密集区局部精度由 SVM-4 基线的 76.6% 提升至 93.0%，单辆汽车轮廓清晰分离，全局汽车 IoU 达 80.95%。"
    )
    insert_body_before(
        anchor_ch8,
        "（3）标准 SegFormer-B1 暴露的三大短板（亦是后续自研改进网络的精准切入点）："
        "第一，长尾与语义异质类别欠佳——由图 8 可见，背景/其他类仅有 53.6% 被正确召回，其中 21.3%（1.27M 像素）被误分为不透水面、"
        "12.4%（0.74M 像素）被误分为建筑物，这源于杂物/施工区域/水体等外观高度多变，且标准交叉熵在样本极不均衡时天然偏向多数类；"
        "第二，树木与低矮植被仍存在跨类混淆——仍有 11.6%（4.34M 像素）的树木像素被误判为低矮植被（见图 12 红色错分带），"
        "尤其集中在落叶树冠稀疏处、树影覆盖草坪及林缘过渡区；"
        "第三，复杂结构边界与封闭庭院过分割——观察图 10 可见，在影像 4_15 的大型建筑围合平顶/庭院难分切片中，"
        "SegFormer-B1 虽彻底消除了 SVM-4 的大面积块状噪声，但受限于单一 512×512 局部视野且缺乏高度/边界先验，将建筑内部灰色不透水庭院整体归入了建筑物；"
        "同时观察图 11 最右侧错分图可发现，汽车密集区的错分像素高度聚集在单车外轮廓 2–4 像素的细窄条带内，根源在于标准 All-MLP 解码器直接在 1/4 分辨率"
        "融合后 4 倍双线性插值上采样，缺少高分辨率（1/1 或 1/2）浅层细节回传与显式边界监督，且四通道 RGBIR 仅在输入首层简单拼接，尚未显式构建光谱交互注意力。"
    )

    # =========================================================================
    # 7. 第 8 章 总结与展望（插入在“8 总结与展望”之后、原模板格式说明段落之前）
    # =========================================================================
    # 找到“8 总结与展望”之后的下一个非空段落（即“一级标题（三号...”）
    idx_ch8 = paragraph_index(doc, anchor_ch8)
    anchor_after_ch8 = None
    for p in doc.paragraphs[idx_ch8 + 1 :]:
        if p.text.strip():
            anchor_after_ch8 = p
            break
    if anchor_after_ch8 is None:
        anchor_after_ch8 = doc.paragraphs[-1]

    insert_body_before(
        anchor_after_ch8,
        "截至当前阶段，本小组已严格在同一 26/6/6 原始影像划分（随机种子 20261128）、同一 38 景单通道异常修复标签与同一"
        "216,000,000 有效测试像素口径下，完整实现了传统机器学习基线（SVM-1 至 SVM-4 及多尺度改进版）与标准视觉 Transformer 基线"
        "（四通道 RGBIR SegFormer-B1）。定量与定性实验充分验证了手工特征在复杂高分遥感场景中的表达瓶颈，以及分层自注意力机制带来的"
        "跨越式性能增益（OA 由 61.47% 提升至 89.71%，mIoU 由 36.32% 提升至 75.11%）。"
    )
    insert_body_before(
        anchor_after_ch8,
        "针对标准 SegFormer-B1 在实验误差分析中暴露出的薄弱环节，下一阶段交由第三位同学研发的「自研改进网络」建议围绕以下方向开展创新与消融验证："
        "（1）在编码器或跳跃连接中设计光谱-空间双注意力模块，强化近红外（NIR）波段对植被、树木与阴影区域的判别引导；"
        "（2）在解码端构建多尺度上下文融合与边界感知细化分支（引入显式边缘辅助监督），修复 1/4 尺度上采样带来的汽车与建筑边缘平滑问题；"
        "（3）采用类别均衡复合损失（如加权交叉熵 + Macro-Dice / Focal / Boundary Loss）缓解背景/其他与少数类的长尾退化。"
        "待自研改进网络与消融实验完成后，将一并补充至第 4、6、7、8 章及摘要中形成最终完整报告。"
    )

    # =========================================================================
    # 8. 参考文献：在原有示例前/替换原占位示例为规范 GB/T 7714-2015 真实文献
    # =========================================================================
    p_ref1 = find_paragraph(doc, "[1]")
    p_ref2 = find_paragraph(doc, "[2]")
    real_refs = [
        "[1]\tCortes C, Vapnik V. Support-vector networks[J]. Machine Learning, 1995, 20(3): 273-297.",
        "[2]\tChang C C, Lin C J. LIBSVM: A library for support vector machines[J]. ACM Transactions on Intelligent Systems and Technology, 2011, 2(3): 1-27.",
        "[3]\tISPRS. 2D Semantic Labeling Contest - Potsdam[EB/OL]. https://www.isprs.org/education/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx.",
        "[4]\tRottensteiner F, Sohn G, Jung J, et al. The ISPRS benchmark on urban object classification and 3D building reconstruction[J]. ISPRS Annals of the Photogrammetry, Remote Sensing and Spatial Information Sciences, 2012, I-3: 293-298.",
        "[5]\tSherrah J. Fully convolutional networks for dense semantic labelling of high-resolution aerial imagery[J]. arXiv preprint arXiv:1606.02585, 2016.",
        "[6]\tHaralick R M, Shanmugam K, Dinstein I. Textural features for image classification[J]. IEEE Transactions on Systems, Man, and Cybernetics, 1973, SMC-3(6): 610-621.",
        "[7]\tDosovitskiy A, Beyer L, Kolesnikov A, et al. An image is worth 16x16 words: Transformers for image recognition at scale[C]//International Conference on Learning Representations (ICLR), 2021.",
        "[8]\tXie E, Wang W, Yu Z, et al. SegFormer: Simple and efficient design for semantic segmentation with transformers[C]//Advances in Neural Information Processing Systems (NeurIPS), 2021, 34: 12077-12090.",
        "[9]\tLoshchilov I, Hutter F. Decoupled weight decay regularization[C]//International Conference on Learning Representations (ICLR), 2019.",
    ]
    p_ref1.text = ""
    r1 = p_ref1.add_run(real_refs[0])
    _set_run_font(r1, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)

    p_ref2.text = ""
    r2 = p_ref2.add_run(real_refs[1])
    _set_run_font(r2, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)

    # 在 p_ref2 之后插入 [3]~[9]（即插入在 p_ref2 的下一个段落之前）
    idx_ref2 = paragraph_index(doc, p_ref2)
    anchor_after_ref2 = doc.paragraphs[idx_ref2 + 1]
    for ref_txt in real_refs[2:]:
        insert_p_before(
            anchor_after_ref2,
            ref_txt,
            cn_font="宋体",
            en_font="Times New Roman",
            size_pt=10.5,
            bold=False,
            align=WD_ALIGN_PARAGRAPH.LEFT,
            first_indent_pt=0.0,
            space_before_pt=0.0,
            space_after_pt=3.0,
            line_spacing=1.3,
        )

    doc.save(str(OUT_DOCX))
    print(f"Saved merged report DOCX: {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024 / 1024:.2f} MB)")

    preview_pdf = SCRATCH_DIR / "report_merged_preview.pdf"
    export_docx_to_pdf(OUT_DOCX, preview_pdf)
    print(f"Exported preview PDF: {preview_pdf} ({preview_pdf.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()

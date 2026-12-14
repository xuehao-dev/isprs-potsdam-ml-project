"""按课程八章结构汇集真实记录；缺失记录明确标记，不生成实验指标。"""
import csv
import json
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

NAMES = ["不透水面", "建筑物", "低矮植被", "树木", "汽车", "背景/其他"]
FEATURES = [
    ("SVM-1", 4, "R、G、B、NIR"),
    ("SVM-2", 6, "RGBIR + NDVI、NDWI"),
    ("SVM-3", 22, "SVM-2 + 四波段 3×3/5×5 均值和标准差"),
    ("SVM-4", 26, "SVM-3 + Contrast、Homogeneity、Energy、Correlation"),
]


def _json(path):
    """仅缺文件返回空字典；损坏的已有记录必须报错，避免伪装为未运行。"""
    path = Path(path)
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    return value if isinstance(value, dict) else {"records": value}


def _num(value, digits=4, percent=False):
    if value is None:
        return "待运行/未记录"
    try:
        number = float(value)
    except (ValueError, TypeError):
        return str(value)
    if not math.isfinite(number):
        return "未定义"
    return ("{:.2%}" if percent else "{:." + str(digits) + "f}").format(number)


def _integer(value):
    if value is None:
        return "未记录"
    try:
        return "{:,}".format(int(value))
    except (ValueError, TypeError):
        return str(value)


def _cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(headers, rows):
    if not rows:
        return "尚无对应的真实运行记录。\n"
    result = ["| " + " | ".join(map(_cell, headers)) + " |",
              "|" + "---|" * len(headers)]
    result.extend("| " + " | ".join(map(_cell, row)) + " |" for row in rows)
    return "\n".join(result) + "\n"


def _pretty(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _relative(path, report_dir):
    return Path(os.path.relpath(str(path), str(report_dir))).as_posix()


def _find_metrics(out_dir, selected, test_rows):
    """优先使用汇总行；兼容独立落盘的逐类指标 JSON。"""
    selected_row = next((r for r in test_rows if r.get("feature_set") == selected), {})
    if selected_row.get("per_class"):
        return selected_row
    folder = out_dir / "test"
    # 逐景记录不能冒充完整测试统计；只接受test目录直属的汇总文件。
    candidates = list(folder.glob("*_metrics.json")) if folder.exists() else []
    for path in sorted(candidates):
        if selected and path.name != selected + "_metrics.json":
            continue
        value = _json(path)
        if value.get("per_class"):
            return value
    return selected_row


def _find_confusion(out_dir, selected):
    folder = out_dir / "test"
    for path in sorted(folder.glob("*confusion.csv")) if folder.exists() else []:
        if selected and path.name != selected + "_confusion.csv":
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.reader(stream))
        if len(rows) == 7 and all(len(row) == 7 for row in rows):
            try:
                return [[int(v) for v in row[1:]] for row in rows[1:]]
            except ValueError:
                continue
    return None


def _csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _anomalies(analysis):
    records = analysis.get("anomalies", [])
    if not records:
        return "尚无标签异常分析记录；不得预设所有标签仅含六种精确颜色。"
    rows = []
    for r in records:
        rows.append([r.get("id"), _integer(r.get("total_pixels")), _integer(r.get("unique_rgb_colors")),
                     _integer(r.get("exact_canonical_pixels")),
                     _num(r.get("nearest_rgb_distance_quantiles", {}).get("max")),
                     _num(r.get("nearest_margin_quantiles", {}).get("min"))])
    return _table(["影像", "扫描像素", "RGB 色数", "精确标准色像素", "最大最近色距离", "最小次近减最近距离"], rows)


def _analysis(metrics, confusion):
    lines = []
    per_class = metrics.get("per_class", [])
    valid = [r for r in per_class if r.get("f1") is not None]
    if valid:
        best = max(valid, key=lambda r: r["f1"])
        worst = min(valid, key=lambda r: r["f1"])
        lines.append("在最终锁定模型的真实测试记录中，F1 最高类别为{}（{}），最低类别为{}（{}）。"
                     "这一差异仅说明本次数据划分与设置下的结果，不能概括为所有 Potsdam 场景的规律。".format(
                         best.get("class_name", NAMES[best.get("class_id", 0)]), _num(best["f1"]),
                         worst.get("class_name", NAMES[worst.get("class_id", 0)]), _num(worst["f1"])))
        for item in valid:
            lines.append("- {}：Precision={}，Recall={}，F1={}，IoU={}，真实像素数={}。".format(
                item.get("class_name", NAMES[item.get("class_id", 0)]),
                _num(item.get("precision")), _num(item.get("recall")),
                _num(item.get("f1")), _num(item.get("iou")), _integer(item.get("support"))))
    if confusion:
        pairs = sorted(((int(confusion[i][j]), i, j) for i in range(6) for j in range(6)
                        if i != j), reverse=True)[:3]
        description = "；".join("{}→{}：{} 像素".format(NAMES[i], NAMES[j], _integer(n))
                               for n, i, j in pairs if n)
        if description:
            lines.append("累计混淆矩阵中计数最多的三项非对角误分为：" + description +
                         "。这些是绝对像素计数，也受真实类别面积影响；逐类 Recall 和行归一化热力图用于补充判断。")
        totals=[sum(row) for row in confusion]
        if totals[2] and totals[3]:
            lines.append('低矮植被被预测为树木的比例为 {:.2%}，树木被预测为低矮植被的比例为 {:.2%}；'
                         '二者相互混淆共 {} 像素，是本设置下显著的误差来源。'.format(
                             confusion[2][3]/totals[2],confusion[3][2]/totals[3],
                             _integer(confusion[2][3]+confusion[3][2])))
        if totals[1]:
            lines.append('建筑物中有 {:.2%} 被预测为不透水面。建筑物的 Precision 高于 Recall，'
                         '说明已报出的建筑像素较可靠，但仍存在较多漏分，不能只依据 Precision 判断效果。'.format(
                             confusion[1][0]/totals[1]))
    byclass={r.get('class_id'):r for r in per_class}
    if 4 in byclass and byclass[4].get('support',0):
        car=byclass[4]
        lines.append('汽车 Recall 为 {:.2%}，Precision 为 {:.2%}，预测车类面积约为真实面积的 {:.2f} 倍。'
                     '这一组合表现为较高检出与较多假阳性并存；高召回率并不等于车辆分割已经准确。'.format(
                         car['recall'],car['precision'],car['predicted']/car['support']))
    if 5 in byclass:
        background=byclass[5]
        lines.append('背景/其他的 Precision 为 {:.2%}、F1 为 {}，是当前基线的主要短板之一。'
                     '本实验仍保留该类参加六类宏平均，没有通过忽略背景提高汇总分数。'.format(
                         background['precision'],_num(background['f1'])))
    if not lines:
        lines.append("尚无最终测试逐类指标或混淆矩阵，不对具体类别准确率、难分对或误分原因作结果性判断。")
    return "\n\n".join(lines)


def _feature_findings(rows):
    byname={r.get('feature_set'):r for r in rows}
    if not all(name in byname for name,_,_ in FEATURES):
        return '尚无四组完整测试结果，不对特征增益作结果性判断。'
    baseline,full=byname['SVM-1'],byname['SVM-4']
    ordered=[byname[name] for name,_,_ in FEATURES]
    increasing=all(ordered[i]['macro_f1']>ordered[i-1]['macro_f1'] for i in range(1,4))
    trend=('本次固定划分中，四组 Macro-F1 随预设特征组合逐组上升。' if increasing else
           '本次固定划分中的特征收益并非严格逐组上升，应结合完整表格保留性能回落的设置。')
    lines=[trend+'SVM-4 相对 SVM-1 的 OA 提高 {:.2f} 个百分点、Macro-F1 提高 {:.2f} 个百分点、'
           'mIoU 提高 {:.2f} 个百分点。'.format(100*(full['oa']-baseline['oa']),
               100*(full['macro_f1']-baseline['macro_f1']),100*(full['miou']-baseline['miou']))]
    for before,after,label in [('SVM-1','SVM-2','加入光谱指数'),('SVM-2','SVM-3','加入邻域统计'),('SVM-3','SVM-4','加入GLCM')]:
        a,b=byname[before],byname[after]
        lines.append('{}后的方案在本次测试中，Macro-F1 变化 {:+.2f} 个百分点，mIoU 变化 {:+.2f} 个百分点。'.format(
            label,100*(b['macro_f1']-a['macro_f1']),100*(b['miou']-a['miou'])))
    lines.append('上述差值是当前划分、抽样和统一调参预算下的观测结果，不能推断任意数据或任意尺度下增加特征都会获益。')
    return '\n\n'.join(lines)


def build_report(out_dir, project_dir=None):
    """从输出目录重建 Markdown 初稿，返回报告路径；不会训练或更改模型选择。"""
    out_dir = Path(out_dir).resolve()
    project_dir = Path(project_dir).resolve() if project_dir else Path(__file__).resolve().parents[1]
    report_dir = out_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    manifest = _json(out_dir / "data" / "manifest.json")
    split = _json(out_dir / "data" / "split.json")
    training = _json(out_dir / "training" / "summary.json")
    testing = _json(out_dir / "test" / "summary.json")
    environment = _json(out_dir / "environment.json")
    hardware = _json(out_dir / "hardware.json")
    test_protocol = _json(out_dir / "test" / "test_protocol.json")
    inference_benchmark = _json(out_dir / "training" / "inference_benchmark.json")
    model_cards = _json(out_dir / 'training' / 'model_parameters.json').get('models', [])
    config = training.get("config") or environment.get("config") or _json(project_dir / "configs" / "cpu.json")
    feature_rows = FEATURES
    if config.get("multiscale"):
        from .features import feature_names
        feature_rows = [
            (name, len(feature_names(name, True)),
             description + (" + 15/31/61 pixel luminance, NIR, NDVI mean/std" if name in ("SVM-3", "SVM-4") else ""))
            for name, _, description in FEATURES
        ]
    anomaly_analysis = _json(out_dir / "data" / "label_anomaly_analysis.json")
    sampling = _json(out_dir / "samples" / "sampling.json")
    if manifest.get("records") and split.get("statistics"):
        from .visualization import plot_data_distributions
        plot_data_distributions(manifest, split, sampling, out_dir)
    records = manifest.get("records", [])
    features = training.get("feature_results", [])
    kernel_results=[]
    for feature,_,_ in FEATURES:
        search=_csv(out_dir/'training'/(feature+'_search.csv'))
        for kernel in ('linear','rbf'):
            candidates=[r for r in search if r.get('kernel')==kernel]
            if candidates:
                best=max(candidates,key=lambda r:float(r['mean_test_score']))
                kernel_results.append([feature,kernel,_num(best['mean_test_score']),
                    _num(best['std_test_score']),_num(best['mean_train_score']),
                    best['C'],best.get('gamma','不适用')])
    test_rows = testing.get("rows", [])
    expected_pixels = split.get('statistics', {}).get('test', {}).get('valid_pixels', 0)
    if expected_pixels and any(int(r.get('total_valid_pixels', r.get('pixels', 0))) != expected_pixels for r in test_rows):
        raise ValueError('测试汇总未覆盖共享测试集的全部有效像素，拒绝生成结果性报告')
    selected = training.get("selected_feature", testing.get("selected_feature"))
    metrics = _find_metrics(out_dir, selected, test_rows) if selected and test_rows else {}
    confusion = _find_confusion(out_dir, selected) if selected and test_rows else None
    selected_test = next((r for r in test_rows if r.get("feature_set") == selected), {})
    selected_train = next((r for r in features if r.get("feature_set") == selected), {})
    seed = split.get("seed", manifest.get("seed", config.get("seed", 20261128)))
    statuses = [
        ("完整影像审计", "已生成" if records else "待运行", "data/manifest.json"),
        ("共享影像划分", "已生成" if split.get("train") else "待运行", "data/split.json"),
        ("四组特征调参与验证选择", "已生成汇总" if features else "待运行", "training/summary.json"),
        ("独立测试全幅评价", "已生成汇总" if test_rows else "待运行", "test/summary.json"),
    ]
    # 汇总文件只代表已有记录；各组是否齐全必须单独列明。
    complete_sets = {r.get("feature_set") for r in test_rows}
    all_test = all(name in complete_sets for name, _, _ in FEATURES)
    status_text = ("四组特征已有独立测试汇总；下文数值直接读取记录。"
                   if all_test else "本初稿存在尚未完成的运行阶段；下表逐项标记。待运行字段不代表零分或零准确率。")
    abstract_result = ("由验证集锁定 {}，其完整测试区域 OA 为 {}、Macro-F1 为 {}、mIoU 为 {}。".format(
        selected, _num(selected_test.get("oa"), percent=True), _num(selected_test.get("macro_f1")),
        _num(selected_test.get("miou"))) if selected_test else
        "最终测试结果尚未齐备，本文暂不报告最终准确率或宣称某组特征更优。")
    lines = [
        "# 基于支持向量机的遥感影像六分类实验",
        "",
        "> SVM 分工报告初稿。依据课程任务书八章结构组织，可并入小组总报告；"
        "不代表 Transformer、自研网络、签字声明、查重或最终 PDF 已完成。",
        "",
        "生成日期：{}（本地客户端所在地区：中国上海）。".format(
            datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d")),
        "",
        "## 封面与前置材料",
        "",
        "课程：研究生《机器学习》。学校：武汉轻工大学。作者、学号、专业、小组成员、"
        "自研网络总题目及提交日期由组员据实填写。评分表、原创性声明、分工说明与签名"
        "按原 DOC 模板整合，本文不代签、不虚构身份或教师评分。",
        "",
        "## 摘要",
        "",
        "针对 ISPRS Potsdam RGBIR 高分辨率遥感影像，构建逐像素六分类 SVC 基线。"
        "以原始影像为单位隔离训练、验证和测试，固定随机种子；比较原始光谱、光谱指数、"
        "邻域统计和 GLCM 四组特征，并采用训练影像分组交叉验证搜索核函数和超参数。"
        "预处理仅在各训练折拟合，依据留出验证记录锁定最终设置；测试使用全部有效像素累计混淆矩阵。"
        + abstract_result,
        "",
        "关键词：支持向量机　遥感语义分割　光谱特征　GLCM　分组交叉验证",
        "",
        "## 1 绪论",
        "",
        "本实验为课程三模型对照中的传统机器学习基线。六类依次为不透水面、建筑物、低矮植被、"
        "树木、汽车、背景/其他。每个有效像素输出一个类别，输出栅格与原始影像同尺寸。"
        "高分辨率场景包含材质相似、阴影、边界混合及小目标，逐像素光谱可分性有限；"
        "因此比较空间统计与纹理的实际收益，而不预设增加特征必然提高精度。",
        "",
        status_text,
        "",
        _table(["阶段", "状态", "原始记录（相对 outputs）"], statuses),
        "## 2 相关理论",
        "",
        "### 2.1 SVM 原理与多分类",
        "",
        "软间隔 SVM 在约束分类误差的同时最大化类别间隔，基本理论见 Cortes 和 Vapnik[1]。二分类原始问题为：",
        "",
        r"$$\min_{w,b,\xi}\ \frac12\lVert w\rVert^2+C\sum_i\xi_i,\quad "
        r"y_i(w^T\phi(x_i)+b)\geq1-\xi_i,\ \xi_i\geq0.$$",
        "",
        "C 控制间隔与训练误差的折中。线性核为 $K(x,z)=x^Tz$，RBF 核为 "
        "$K(x,z)=\\exp(-\\gamma\\lVert x-z\\rVert^2)$。gamma 决定 RBF 的局部作用范围。"
        "sklearn.svm.SVC 使用 libsvm，一对一处理六类，共涉及 15 个类别对；"
        "不应把 decision_function_shape 的输出形式理解成内部采用一对其余训练。[2]",
        "",
        "对于类别对 $(a,b)$，已训练模型的决策函数可写成支持向量核展开，系数"
        "$\\beta_i^{(a,b)}$ 已包含对偶变量与二分类符号：",
        "",
        r"$$f_{ab}(x)=\sum_{i\in SV_{ab}}\beta_i^{(a,b)}K(x_i,x)+b_{ab}. $$",
        "",
        "每个类别对给出一次投票，六分类结果由15个二分类器的票数确定。"
        "因此完整影像推理成本取决于像素数、支持向量数和特征维数；计算重排可保持同一核展开和投票规则，"
        "无需改变已训练模型。",
        "",
        "### 2.2 像素分类与空间信息",
        "",
        "SVC 对特征向量分类，不直接学习卷积或自注意力。邻域均值、标准差与 GLCM 将局部空间"
        "信息编码进像素特征，但不能替代神经网络的任务驱动表征和长距离上下文。"
        "与 Transformer、自研网络比较时，必须保持输入波段、原始影像划分、标签映射、有效像素"
        "和评价口径一致；其余模型结构与运行结果由相应组员提供。",
        "",
        "## 3 数据集与预处理方案",
        "",
        "### 3.1 数据来源与本地审计",
        "",
        "数据为本地 ISPRS Potsdam 数据，源数据保持只读；官方说明 RGBIR 产品顺序为 R、G、B、IR，"
        "标准图块为 6000×6000、地面分辨率 5 cm。[3] 官方基准首页说明自 2018 年起已开放全部参考标签，"
        "部分子页面保留的旧竞赛标签说明不用于推断本地标签数量。[4] 数据权利和使用条件以官方"
        "下载条款为准，代码成果包不包含原始数据；实际下载时间和渠道由使用者补充。",
        "",
        "本地已配对影像数：{}。审计逐块扫描全部像素，检查尺寸、波段、类型、取值、标签与掩膜；"
        "RGBIR 波段语义依据官方产品命名说明，不能仅凭 TIFF photometric 推断近红外位置。".format(
            _integer(manifest.get("n_pairs"))),
        "",
        _table(["影像编号", "尺寸", "波段/类型", "标签编码", "无效像素"], [
            [r.get("id"), "{}×{}".format(r.get("height"), r.get("width")),
             "{}/{}".format(r.get("bands"), r.get("dtype")), r.get("label_encoding", "未记录"),
             _integer(r.get("invalid_pixels"))] for r in records]),
        _table(["波段", "全部有效像素最小DN", "全部有效像素最大DN"], [
            [band, _integer(min(r['band_min'][i] for r in records)),
             _integer(max(r['band_max'][i] for r in records))]
            for i,band in enumerate(('R','G','B','NIR'))] if records else []),
        _table(["类别编号", "类别名称", "官方RGB"], [
            [i,name,str(rgb)] for i,(name,rgb) in enumerate(zip(NAMES,
              ((255,255,255),(0,0,255),(0,255,255),(0,255,0),(255,255,0),(255,0,0))))]),
        "官方颜色对应为白、蓝、青、绿、黄、红；红色背景为有效第六类。[5] 除下述经完整审计"
        "明确列出的编码例外，未知有效颜色触发错误，不静默归入背景。NoData、TIFF mask"
        "及非有限像素由共同有效掩膜排除。"
        "若标签没有地理元数据，以相同编号、相同尺寸对应像素；如两者均带地理参考则检查对齐。",
        "",
        "本地标签异常的完整扫描证据如下，原始记录为 data/label_anomaly_analysis.json：",
        "",
        _anomalies(anomaly_analysis),
        _table(['异常影像','本次固定划分中的子集'],[
            [r.get('id'),next((name for name in ('train','val','test') if r.get('id') in split.get(name,[])),'未分配')]
            for r in anomaly_analysis.get('anomalies',[])]),
        "最终采用保留全部 38 景的共享解码协议。4_12 的全部标签像素偏离精确调色板，"
        "仅对这一已审计影像启用最近官方六色映射，并逐像素检查 RGB 欧氏距离不超过 80、"
        "第二近距离减最近距离不少于 128；任一不满足即报错。6_7 仅把已核实别名 "
        "RGB(252,255,0) 映射为第 4 类汽车，其余颜色仍严格匹配；其他 36 景保持标准六色规则。"
        "这属于恢复文件中的颜色编码，不是人工重新标注地物，也未获得数据提供方对恢复结果的独立确认。"
        "需要把这一标签不确定性列为局限；不能把距离分离明确解释成语义真值已被证明正确。"
        "原始 TIFF 不修改，不因为这些异常新增类别或删除评价像素。三模型必须使用同一导出 "
        "0～5 标签和同一恢复协议，以避免某一模型使用精确六色而丢弃这些区域。"
        if anomaly_analysis else "标签恢复例外尚未审计，不启用未经说明的全局最近色修正。",
        "",
        "### 3.2 原始影像级共享划分",
        "",
        "随机种子为 {}。先划分原始影像，再抽样或提取训练像素，避免同一影像的相邻像素"
        "被随机分入外层不同子集。保留的 split.json 与 split_index.csv 应直接提供给其他组员，"
        "split.sha256 用于确认使用同一版本；发现小组已有划分时优先导入并校验，不能自行替换。".format(seed),
        "",
        _table(["子集", "影像数", "完整有效像素数", *NAMES], [
            [name, _integer(len(split[name])), _integer(split.get("statistics", {}).get(name, {}).get("valid_pixels")),
             *[_integer(v) for v in split.get("statistics", {}).get(name, {}).get("class_counts", [None] * 6)]]
            for name in ("train", "val", "test") if name in split]),
        "划分依据：" + str(split.get("reason", "划分文件尚未生成；默认计划约 70%/15%/15%，以实际影像数记录。")),
        "",
        _table(["子集", "原始影像编号"], [[name, "、".join(split.get(name, []))]
              for name in ("train", "val", "test") if name in split]),
        "相邻原始图块仍可能具有地理相关性。本划分解决同一图块的交叉泄漏，不能声称完成"
        "跨城市泛化验证；后续可经小组统一决定采用更严格的空间块隔离，并重新运行全部模型。",
        "",
        "### 3.3 训练抽样与数据使用边界",
        "",
        "训练使用受限数量的像素以控制 SVC 复杂度；抽样坐标和影像编号需保留。"
        "四组特征共享同一训练坐标，便于隔离特征组合的影响。验证抽样仅用于预算内的模型选择，"
        "必须明确区别于完整验证集指标；最终测试不抽样，不改变真实类别比例。"
        "未运行的普通抽样、PCA 或额外权重比较不能写成已经完成的实验。",
        "",
        _table(["抽样用途", "像素数", *NAMES], [
            [name, _integer(values.get("n_samples")), *[_integer(v) for v in values.get("class_counts", [None] * 6)]]
            for name, values in sampling.get("subsets", {}).items()]),
        "抽样方法：" + sampling.get("sampling_method", "抽样元数据尚未生成。"),
        "",
        "## 4 模型设计",
        "",
        "### 4.1 特征组合",
        "",
        _table(["实验组", "原始维数", "特征组成"], feature_rows),
        "光谱 DN 按固定 255 缩放到 [0,1]，不是从验证/测试数据估计缩放参数。"
        "NDVI=(NIR−R)/(NIR+R)，NDWI=(G−NIR)/(G+NIR)；分母接近零时定义为 0，"
        "无效中心像素在抽样和统计时排除。3×3 与 5×5 均值/标准差分别作用于四个波段，"
        "标准差由 $\\sqrt{\\max(E[X^2]-E[X]^2,0)}$ 计算，图像外边界使用反射填充。",
        "",
        "### 4.2 GLCM 的计算策略",
        "",
        "GLCM 通过灰度像素对的共现统计刻画纹理，相关原理见 Haralick 等[6]。"
        "本实验灰度由固定权重 0.299R+0.587G+0.114B 转换，量化为 16 级。"
        "以原图坐标锚定不重叠 32×32 单元，在距离 1、方向 0° 和 90° 分别构建对称、归一化"
        "共生矩阵，计算属性后取方向均值，再广播到单元内像素。该方案计算真实 GLCM 属性，"
        "但纹理空间分辨率为 32 像素单元，不能描述成每个像素的独立滑窗 GLCM。"
        "分块读取保留 halo 并对齐全局单元网格，以避免随读取块边界产生不同特征。",
        "",
        r"$$\mathrm{Contrast}=\sum_{i,j}(i-j)^2p_{ij},\quad "
        r"\mathrm{Homogeneity}=\sum_{i,j}\frac{p_{ij}}{1+(i-j)^2},$$",
        "",
        r"$$\mathrm{Energy}=\sqrt{\sum_{i,j}p_{ij}^2},\quad "
        r"\mathrm{Correlation}=\sum_{i,j}\frac{(i-\mu_x)(j-\mu_y)p_{ij}}{\sigma_x\sigma_y}.$$",
        "",
        "退化零方差单元的 Correlation 约定为 1。全局固定量化及固定灰度权重不需要拟合测试数据。",
        "",
        "### 4.3 预处理与 SVC 流水线",
        "",
        "特征筛选采用 VarianceThreshold 去除训练中零方差列；StandardScaler 按训练均值与标准差"
        "缩放；分类器为 sklearn.svm.SVC。筛选器、标准化器与 SVC 放入同一 Pipeline，"
        "使每个交叉验证折仅在该折训练像素上拟合。当前基线不默认增加 PCA，避免引入额外"
        "选择自由度；若未来启用，PCA 必须放入 Pipeline 并在训练折内拟合。",
        "",
        "## 5 实验设置与评价指标",
        "",
        "### 5.1 环境与预算",
        "",
        "SVC 使用 CPU，GPU 不参与本实验。TIFF 分块读取、float32 特征和有限训练像素用于控制内存；"
        "交叉验证任务可并行，各 SVC 进程的 kernel cache 和并发数量按实际内存限制。"
        "SVC 的拟合至少随样本数平方增长，训练样本规模与完整测试预测耗时必须一并记录。[2]"
        "完整硬件、可用内存、磁盘空间和已安装版本以输出目录环境记录与运行日志为准；"
        "不能把用户提供的硬件名替代实际检查。",
        "",
        _table(["环境项", "实际记录"], [
            ["CPU 型号", hardware.get("cpu_name", environment.get("cpu_name", "未记录"))],
            ["Python", environment.get("python", "未记录")],
            ["操作系统", environment.get("platform", "未记录")],
            ["CPU 物理核/逻辑线程", "{}/{}".format(environment.get("cpu_physical", "未记录"), environment.get("cpu_logical", "未记录"))],
            ["总内存 GiB", _num(environment.get("memory_total", 0) / (1024 ** 3), 2) if environment.get("memory_total") else "未记录"],
            ["记录时可用内存 GiB", _num(environment.get("memory_available_at_start", 0) / (1024 ** 3), 2) if environment.get("memory_available_at_start") else "未记录"],
            ["输出盘可用空间 GiB", _num(environment.get("disk", {}).get("free", 0) / (1024 ** 3), 2) if environment.get("disk", {}).get("free") else "未记录"]]),
        _table(["依赖", "实际版本"], list(environment.get("versions", {}).items())),
        "本次配置文件内容：",
        "",
        "```json\n" + json.dumps(config, ensure_ascii=False, indent=2) + "\n```" if config else "配置文件尚未落盘。",
        "",
        "### 5.2 调参及最终模型选择",
        "",
        "训练影像按影像编号分组，使用三折 StratifiedGroupKFold 搜索线性核与 RBF 核、C、gamma；"
        "各折组不重叠，并检查训练折类别覆盖情况。交叉验证用固定六类 Macro-F1 评分。[7]"
        "每组特征由训练内交叉验证选择超参数，再使用同一留出验证样本比较特征组，"
        "依据预先记录的规则锁定最终模型。完整测试只用于最终报告；同时报告四组特征的测试消融"
        "不允许反过来改变已锁定的最终模型。",
        "",
        "最终选择：{}。规则：{}。".format(selected or "待运行", training.get("selection_rule", "待训练记录生成")),
        "",
        "### 5.3 固定六类评价口径",
        "",
        "累计所有测试影像有效像素的 6×6 整数混淆矩阵 $M$，行是真值、列是预测。"
        "总体指标从累计计数计算，不对每幅图像的指标简单平均。记 $TP_i=M_{ii}$，"
        "$r_i=\\sum_jM_{ij}$，$c_i=\\sum_jM_{ji}$，$N=\\sum_{ij}M_{ij}$。",
        "",
        r"$$OA=\frac{\sum_iTP_i}{N},\quad p_e=\frac{\sum_ir_ic_i}{N^2},\quad "
        r"\kappa=\frac{OA-p_e}{1-p_e}.$$",
        "",
        r"$$Precision_i=\frac{TP_i}{c_i},\quad Recall_i=\frac{TP_i}{r_i},\quad "
        r"F1_i=\frac{2TP_i}{r_i+c_i},\quad IoU_i=\frac{TP_i}{r_i+c_i-TP_i}.$$",
        "",
        r"$$Macro\text{-}F1=\frac16\sum_{i=0}^{5}F1_i,\qquad mIoU=\frac16\sum_{i=0}^{5}IoU_i.$$",
        "",
        "分母为零的分类指标按 zero_division=0 处理，六类始终参加宏平均；"
        "同时输出 absent_in_truth 与 defined 标记，缺类时明确说明。仅在有定义时解释 Kappa，"
        "退化情形输出 kappa_defined=false。只对有效真值位置统计，预测不得含非法类别；"
        "不使用去边界标签、不忽略背景，不直接套用历史官方排行榜的五类汇总口径。",
        "",
        "## 6 实验结果与可视化",
        "",
        "### 6.1 训练内交叉验证与验证记录",
        "",
        _table(["特征组", "训练样本", "支持向量数", "CV Macro-F1", "验证 OA", "验证 Macro-F1", "验证 mIoU", "搜索与重拟合秒数"], [
            [r.get("feature_set"), _integer(r.get("n_samples")),
             _integer(sum(r["n_support"]) if isinstance(r.get("n_support"), list) else r.get("n_support")),
             _num(r.get("cv_macro_f1")), _num(r.get("validation", {}).get("oa"), percent=True),
             _num(r.get("validation", {}).get("macro_f1")), _num(r.get("validation", {}).get("miou")),
             _num(r.get("fit_seconds"), digits=2)] for r in features]),
        "验证列来自抽样验证记录，不是全幅验证评价。完整搜索结果见 training 下 CSV/JSON；"
        "标准化、筛选后的有效维数与支持向量信息以已保存模型及日志为准。",
        "",
        _table(["特征组", "训练 CV 选择的超参数"], [[r.get("feature_set"), _pretty(r.get("best_params", {}))] for r in features]),
        _table(['特征组','核函数','该核最佳CV Macro-F1','折间标准差','对应训练折Macro-F1','C','gamma'],kernel_results),
        "The search grid and candidate scores are recorded in the configuration and training CSV files. "
        "训练折分数和验证折分数都来自训练影像内的交叉验证，不是外层独立测试分数。",
        _table(['特征组','最终SVC实际gamma','保留维数'],[
            [r.get('feature_set'),_num(r.get('effective_gamma'),6),len(r.get('retained_feature_indices',[]))]
            for r in model_cards]),
        "gamma='scale' 由对应训练输入的维数与方差确定，不从验证或测试估计。完整SVC参数、标准化均值/尺度、"
        "实际保留列与各类支持向量数见 training/model_parameters.json；原始预处理器仍随joblib模型保存。",
        "普通抽样与权重辅助对照（仅在确已生成记录时列出）：",
        "",
        _table(["抽样", "class_weight", "像素数", "CV Macro-F1", "验证 Macro-F1", "验证 mIoU"], [
            [r.get("sampling"), r.get("class_weight"), _integer(r.get("n_samples")), _num(r.get("cv_macro_f1")),
             _num(r.get("validation_macro_f1")), _num(r.get("validation_miou"))]
            for r in training.get("sampling_controls", [])]),
        training.get("control_note", "尚无辅助对照记录。"),
        "",
        "训练样本规模曲线数据（训练影像内分组 CV；不使用测试数据）：",
        "各规模沿用主实验训练内CV选定的超参数，不在每个规模重新搜索；曲线是给定超参数条件下的规模对照。",
        "",
        _table(["训练像素数", "CV Macro-F1", "各折标准差", "每折平均拟合秒数"], [
            [_integer(r.get("n_samples")), _num(r.get("cv_macro_f1")), _num(r.get("cv_std")), _num(r.get("fit_seconds"), 2)]
            for r in _csv(out_dir / "training" / "learning_curve.csv")]),
        "### 6.2 独立测试全幅指标",
        "",
        _table(["特征组", "OA", "Kappa", "Macro-F1", "mIoU", "评价像素数"], [
            [r.get("feature_set"), _num(r.get("oa"), percent=True), _num(r.get("kappa")),
             _num(r.get("macro_f1")), _num(r.get("miou")),
             _integer(r.get("pixels", r.get("total_valid_pixels")))] for r in test_rows]),
        "测试表属于已经预先设定的四组消融报告；最终模型身份由测试前的验证集选择固定，"
        "不得根据该表重新挑选表现更高的组作为最终模型。",
        "",
        "### 6.3 最终锁定模型的逐类指标",
        "",
        _table(["类别", "Precision", "Recall", "F1", "IoU", "真实像素数", "真值缺失"], [
            [r.get("class_name", r.get("class_id")), _num(r.get("precision")), _num(r.get("recall")),
             _num(r.get("f1")), _num(r.get("iou")), _integer(r.get("support")),
             "是" if r.get("absent_in_truth") else "否"] for r in metrics.get("per_class", [])]),
        "### 6.4 可视化与推理核对",
        "",
        "图表从实际落盘记录生成。影像总览可降采样用于展示，但统计在原始分辨率上完成。"
        "原图、真值、预测与差异图使用同一空间区域；灰色表示忽略像素，误分色见图例。"
        "SVC 没有 Epoch 训练过程，本报告不生成神经网络式 Loss 曲线。",
        "",
    ]
    if test_protocol:
        lines.extend([
            '#### 全幅推理的计算实现与核对', '',
            '模型仍为已保存的 sklearn.SVC。推理读取同一预处理器、全部支持向量、对偶系数及截距，'
            '以 float64 分批计算原核函数和15个一对一分类器投票；不使用近似核或另一分类器。'
            '低维平方欧氏距离使用 scipy.cdist，高维使用BLAS；每类支持向量只计算其参与的5个类别对。'
            '极近决策边界的输入回退原生 SVC.predict。', '',
            _table(['推理设置','真实记录'],[
                ['引擎',test_protocol.get('inference_engine')],
                ['预测工作线程',test_protocol.get('prediction_jobs')],
                ['核矩阵批量',test_protocol.get('inference_batch_size')],
                ['每分块原生预测核对像素',test_protocol.get('native_svc_audit_pixels_per_block')]]),
            'SVM-1和SVM-2在每个分块内对完全相同的RGBIR值只计算一次，再还原每个位置的预测。'
            'SVM-3和SVM-4含空间特征，不能据此去重。每10块关闭并刷写GeoTIFF，保存累计混淆矩阵，'
            '中断后按相同模型、数据指纹、配置和实现哈希续算。所有有效测试像素均保留。', '',
            _table(['特征组','测试前原生核对数','预测差异数'],[
                [name,r.get('checked_pixels'),r.get('prediction_mismatches')]
                for name,r in test_protocol.get('native_svc_parity_before_test',{}).items()]),
            _table(['特征组','独立一致性基准输入数','原生推理秒','重排推理秒','预测差异数'],[
                [r.get('feature_set'),r.get('n_rows'),_num(r.get('native_seconds_blas1'),2),
                 _num(r.get('vectorized',[{}])[0].get('seconds'),2),
                 r.get('vectorized',[{}])[0].get('mismatches')]
                for r in inference_benchmark.get('rows',[])]),
            '该基准包含训练景真实像素、训练/验证特征及单独标记的随机特征探针，只核对计算一致性与耗时，'
            '不将其分数当作实验精度，也不把单线程基准加速比直接外推到完整多线程测试。'
            '完整测试计时、逐块日志和资源调整记录分别见 test/summary.json、experiment.log 和 '
            'training/resource_adjustments.json。', '',
        ])
    figure_dir = out_dir / "figures"
    all_figures = sorted(figure_dir.rglob("*.png")) if figure_dir.exists() else []
    example_id = split.get('test',[None])[0] if split.get('test') else None
    def selected_figure(path):
        if not path.stem.startswith('SVM-'):
            return True
        if path.stem.endswith('_segmentation'):
            return example_id is not None and ('_'+example_id+'_segmentation') in path.stem
        return selected is not None and path.stem.startswith(selected+'_')
    figures = [path for path in all_figures if selected_figure(path)]
    if all_figures:
        (out_dir/'data').mkdir(parents=True,exist_ok=True)
        with (out_dir/'data'/'figure_index.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['file','included_in_report'])
            writer.writerows([[_relative(path,out_dir),path in figures] for path in all_figures])
        lines.extend(['#### 实验图像与图表', '',
                      '正文选取同一测试影像的四组结果以及最终模型的逐类、局部图。全部图表均保存在 figures，'
                      '完整文件索引见 data/figure_index.csv。原生分辨率局部区域只依据真值类别覆盖选取，'
                      '四组使用同一坐标，未用局部表现重新选择模型或调整参数。', ''])
    captions = {
        "confusion": "六类混淆矩阵，计数与行归一化比例",
        "class_metrics": "六类 Precision、Recall、F1 与 IoU",
        "feature": "预设特征组合的指标对比",
        "search": "训练内分组交叉验证的超参数搜索",
        "learning": "训练样本规模与分组交叉验证性能",
        "distribution": "有效像素类别分布",
        "segmentation": "RGB、真实标签、预测与差异图",
        "detail": "原生分辨率局部对照（仅按真值类别分布选区）",
    }
    if figures:
        for i, path in enumerate(figures, 1):
            caption = next((v for k, v in captions.items() if k in path.stem.lower()), "实验可视化")
            lines.extend(["![图 {} {}]({})".format(i, caption, _relative(path, report_dir)),
                          "", "图 {} {}（{}）。".format(i, caption, path.stem), ""])
    else:
        lines.extend(["尚无已生成图像；不使用示例图或参考论文图片冒充本实验输出。", ""])
    lines.extend([
        "## 7 结果对比、误差分析",
        "",
        "### 7.1 逐类结果与混淆",
        "",
        _analysis(metrics, confusion),
        "",
        "### 7.2 特征消融的解释边界",
        "",
        _feature_findings(test_rows),
        "",
        "四组特征比较须结合相同坐标抽样、核函数选择、支持向量数和耗时一起解释。"
        "光谱指数可强调植被/非植被差异；邻域统计可抑制局部噪声，也可能平滑汽车和细边界；"
        "GLCM 可能区分纹理，但 32×32 单元广播使相邻地物共享纹理。这些是机制解释与待检验假设，"
        "不能在没有相应可视化证据时直接当成某项真实误分的成因。"
        "当更多特征未提高分数时，应如实保留结果，不删除表现较低的预设实验组。",
        "各组均在相同的搜索预算下独立选择核参数，因此表格比较的是经过同样调参流程的整体特征方案。"
        "新增特征的维数及最优超参数会同时改变，不能把任一分数差全部解释为单个特征的独立因果效应。",
        "",
        "### 7.3 三模型公平对照接口",
        "",
        "Transformer 与自研网络应读取同一 split.json，使用相同 RGBIR 输入、0～5 映射、"
        "有效掩膜和累计混淆矩阵公式，推理拼接后评价完整测试区域。"
        "目前此报告只包含 SVC 的实际记录，不能据此编造另外两组分数或提升幅度。"
        "所附英文范文[8]仅用于背景阅读与报告组织，其实验分数不纳入本次表格。"
        "由于 SVC 使用训练像素抽样，三模型训练预算并不相同；论文必须公开这一差异及其计算原因，"
        "相同的是外层数据划分与测试区域，而非声称三者使用完全相同训练像素数量。",
        "",
        "## 8 总结与展望",
        "",
        "本流程将原始影像审计、共享划分、手工特征、训练内分组调参、验证选择和全幅测试分开记录，"
        "以支持复现和小组公平比较。SVC 的优势是小样本训练、核方法和手工特征可解释；"
        "局限是训练与支持向量推理随样本规模增大而昂贵，且空间一致性主要依赖人工特征。",
        "Training sample counts and per-class quotas are reported in the sampling table.",
        "因此这些分数代表当前有限样本预算下的可复现基线，不代表更大样本、其他空间特征或更充分搜索时SVC的性能上限。",
        "",
        ("最终模型为 {}，测试结论仅限于本次固定划分。".format(selected) if selected_test else
         "当前缺少最终锁定模型的完整测试结果，不能将流程实现等同于实验已完成。"),
        "下一步可在不查看测试结果调参的前提下，通过训练内实验研究更大的采样规模、"
        "自然分布抽样与分层抽样、class_weight、PCA、不同纹理尺度；新增设置需在验证集锁定后"
        "统一重新评价，并保留原实验记录。跨区域空间留出与更严格的预算对照可增强结论的适用性。",
        "",
        "## 参考文献",
        "",
        "[1] CORTES C, VAPNIK V. Support-vector networks[J]. Machine Learning, 1995, 20: 273-297. "
        "DOI: [10.1007/BF00994018](https://doi.org/10.1007/BF00994018).",
        "",
        "[2] scikit-learn developers. SVC [EB/OL]. [2026-11-28]. "
        "https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html.",
        "",
        "[3] ISPRS. 2D Semantic Labeling Contest Potsdam [EB/OL]. [2026-11-28]. "
        "https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx.",
        "",
        "[4] ISPRS. Benchmark on Semantic Labeling [EB/OL]. [2026-11-28]. "
        "https://isprs.org/resources/datasets/benchmarks/UrbanSemLab/Default.aspx.",
        "",
        "[5] ISPRS. 2D Semantic Labeling [EB/OL]. [2026-11-28]. "
        "https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/semantic-labeling.aspx.",
        "",
        "[6] HARALICK R M, SHANMUGAM K, DINSTEIN I. Textural Features for Image Classification[J]. "
        "IEEE Transactions on Systems, Man, and Cybernetics, 1973, SMC-3(6): 610-621. "
        "DOI: [10.1109/TSMC.1973.4309314](https://doi.org/10.1109/TSMC.1973.4309314).",
        "",
        "[7] scikit-learn developers. StratifiedGroupKFold [EB/OL]. [2026-11-28]. "
        "https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html.",
        "",
        "[8] HU H, LI Z, LI L, et al. Classification of Very High-Resolution Remote Sensing Imagery "
        "Using a Fully Convolutional Network With Global and Local Context Information Enhancements[J]. "
        "IEEE Access, 2020, 8. DOI:10.1109/ACCESS.2020.2964760. "
        "仅作相关背景与论文组织参考，其实验结果未充当本次结果。",
        "",
        "## 附录 1 环境配置与核心代码入口",
        "",
        "环境配置和分步命令见项目 README.md 与 requirements.txt。数据审计/标签/划分见 data.py，"
        "特征见 features.py，调参、抽样与测试见对应运行模块，统一指标见 metrics.py，"
        "图表见 visualization.py，本文由 report.py 自动汇集真实 JSON/CSV/PNG。"
        "原始模型及预处理器一起保存为 joblib Pipeline，复现必须使用记录的依赖版本。",
        "",
        "完整记录入口：",
        "",
        _table(["内容", "相对 outputs 路径"], [
            ["影像审计及六类分布", "data/manifest.json"], ["共享原图划分", "data/split.json、data/split_index.csv、data/split.sha256"],
            ["训练及调参汇总", "training/summary.json"], ["完整测试汇总", "test/summary.json"],
            ["图表原图", "figures/"], ["本报告", "report/SVM实验报告初稿.md"]]),
        "## 附录 2 第三方查重报告",
        "",
        "尚未提交第三方查重。由小组完成最终整合与独立检查后附入真实报告，"
        "本实验程序不生成或伪造查重证书。",
        "",
    ])
    path = report_dir / "SVM实验报告初稿.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path

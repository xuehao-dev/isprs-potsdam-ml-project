"""完整测试结束后，仅依据真值计数选取可复核的原生分辨率局部图。

本模块不训练、不预测、不计算模型选择分数，也不修改原始数据。
三类局部图的坐标对所有 SVM 特征组完全相同，坐标及选择依据另存。
"""

import csv
import json
import logging
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from .data import NAMES, write_json
from .features import FEATURE_SETS
from .visualization import plot_segmentation


_REGIONS = [
    ('car', '汽车密集区域', (4,)),
    ('vegetation', '低矮植被与树木混合区域', (2, 3)),
    ('built', '建筑物与不透水面混合区域', (0, 1)),
]


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _anchors(length, crop=512):
    """末端锚定保留原生像素，避免边界裁块缩小或插值放大。"""
    if length <= 0:
        raise ValueError('影像尺寸必须为正')
    if length <= crop:
        return [0]
    starts = list(range(0, length - crop + 1, crop))
    if starts[-1] != length - crop:
        starts.append(length - crop)
    return starts


def _validate_completion(out_dir, manifest, split, training, summary):
    """拒绝从中断的全幅测试文件产生貌似完整的论文局部图。"""
    expected_ids = list(split['test'])
    if not expected_ids or set(summary.get('full_test_images', [])) != set(expected_ids):
        raise ValueError('完整测试汇总未覆盖统一划分的全部测试影像')
    if summary.get('selected_feature') != training.get('selected_feature'):
        raise ValueError('测试汇总与验证阶段冻结的最终特征组不一致')
    if training.get('selected_feature') not in FEATURE_SETS:
        raise ValueError('训练阶段最终特征组无效')
    run_key = summary.get('run_key')
    if not run_key:
        raise ValueError('测试汇总缺少 run_key')
    by_id = {record['id']: record for record in manifest['records']}
    if set(expected_ids) - set(by_id):
        raise ValueError('测试影像不在审计清单中')
    expected_pixels = sum(sum(by_id[key]['class_counts']) for key in expected_ids)
    rows = summary.get('rows', [])
    if len(rows) != len(FEATURE_SETS) or {row.get('feature_set') for row in rows} != set(FEATURE_SETS):
        raise ValueError('完整测试汇总缺少四组模型结果')
    for row in rows:
        if int(row.get('total_valid_pixels', -1)) != expected_pixels:
            raise ValueError('测试汇总有效像素数量与全像素审计不一致')
    for key in expected_ids:
        record = by_id[key]
        folder = out_dir / 'test/tiles' / key
        complete = folder / 'complete.json'
        if not complete.exists() or _read_json(complete).get('run_key') != run_key:
            raise ValueError('测试影像尚未完成或 run_key 不匹配: {}'.format(key))
        expected_shape = (int(record['height']), int(record['width']))
        with rasterio.open(out_dir / 'data/labels_id' / (key + '.tif')) as truth:
            if truth.count != 1 or (truth.height, truth.width) != expected_shape:
                raise ValueError('导出真值与原始影像尺寸不一致: {}'.format(key))
        for feature in FEATURE_SETS:
            with rasterio.open(folder / (feature + '.tif')) as prediction:
                if prediction.count != 1 or (prediction.height, prediction.width) != expected_shape:
                    raise ValueError('完整测试预测尺寸不正确: {}/{}'.format(key, feature))
                if prediction.tags().get('run_key') != run_key:
                    raise ValueError('预测 TIFF 的 run_key 不匹配: {}/{}'.format(key, feature))
    return by_id, run_key


def generate_detail_figures(out_dir, root=None):
    """显式调用后生成三个区域×四组模型的 12 张局部对照图，返回索引。

    所需输入：data/manifest.json、data/split.json、data/labels_id/*.tif、
    training/summary.json，以及已经完成的 test/summary.json 和全部预测 TIFF。
    选择只使用 ID 真值计数，不依据预测好坏；这些区域仅供定性说明，
    不参与超参数、特征组选择或定量指标计算。
    """
    out_dir = Path(out_dir).resolve()
    summary_path = out_dir / 'test/summary.json'
    if not summary_path.exists():
        raise FileNotFoundError('完整测试汇总尚未生成，拒绝提前选图: {}'.format(summary_path))
    manifest = _read_json(out_dir / 'data/manifest.json')
    split = _read_json(out_dir / 'data/split.json')
    training = _read_json(out_dir / 'training/summary.json')
    summary = _read_json(summary_path)
    by_id, run_key = _validate_completion(out_dir, manifest, split, training, summary)
    root = Path(manifest['root'] if root is None else root).resolve()
    candidates = []
    with rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024, GDAL_NUM_THREADS='1'):
        # 先只读真值。固定影像、行、列顺序使同分选择完全可重复。
        for key in sorted(split['test']):
            record = by_id[key]
            height, width = int(record['height']), int(record['width'])
            with rasterio.open(out_dir / 'data/labels_id' / (key + '.tif')) as truth:
                for row in _anchors(height):
                    for col in _anchors(width):
                        h, w = min(512, height), min(512, width)
                        ids = truth.read(1, window=Window(col, row, w, h))
                        valid = ids != 255
                        if np.any(valid & (ids > 5)):
                            raise ValueError('导出标签存在未声明的类别编号: {}'.format(key))
                        counts = np.bincount(ids[valid], minlength=6).astype(np.int64)
                        n = int(counts.sum())
                        if n:
                            candidates.append({'id': key, 'row': row, 'col': col, 'height': h,
                                               'width': w, 'class_counts': counts.tolist(),
                                               'valid_pixels': n,
                                               'invalid_pixels': int(ids.size - n)})
            logging.info('DETAIL CANDIDATES %s scanned truth-only windows', key)
    if not candidates:
        raise ValueError('测试真值没有任何有效像素，无法生成局部对照图')
    selected, used_ids = [], set()
    for category, title, classes in _REGIONS:
        available = [region for region in candidates if region['id'] not in used_ids]
        if not available:
            available = candidates
        # Python max 在同分时保留列表中的第一个，即固定 ID/row/col 顺序。
        region = max(available, key=lambda item: min(item['class_counts'][c] for c in classes) / item['valid_pixels'])
        region = dict(region)
        score = min(region['class_counts'][c] for c in classes) / region['valid_pixels']
        formula = 'count[4]/valid_pixels' if category == 'car' else 'min(count[{}],count[{}])/valid_pixels'.format(*classes)
        region.update({'region': category, 'title': title, 'selection_score': float(score),
                       'selection_rule': '优先未使用的测试影像，在其512原生窗口中最大化{}；同分按ID、行、列顺序取首个'.format(formula),
                       'target_class_ids': list(classes), 'target_present': bool(score > 0)})
        selected.append(region)
        used_ids.add(region['id'])
    figures = []
    figure_dir = out_dir / 'figures'
    figure_dir.mkdir(parents=True, exist_ok=True)
    # 选区完成后才读取 RGB 和预测，确保预测表现不参与坐标选择。
    with rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024, GDAL_NUM_THREADS='1'):
        for region in selected:
            key = region['id']
            win = Window(region['col'], region['row'], region['width'], region['height'])
            with rasterio.open(root / by_id[key]['image']) as source:
                if (source.height, source.width) != (by_id[key]['height'], by_id[key]['width']):
                    raise ValueError('原始影像尺寸在审计后发生变化: {}'.format(key))
                rgb = np.moveaxis(source.read([1, 2, 3], window=win), 0, -1)
            with rasterio.open(out_dir / 'data/labels_id' / (key + '.tif')) as source:
                truth = source.read(1, window=win)
            expected_shape = (region['height'], region['width'])
            if truth.shape != expected_shape or rgb.shape[:2] != expected_shape:
                raise ValueError('局部 RGB 与真值尺寸不匹配: {}'.format(key))
            for feature in FEATURE_SETS:
                with rasterio.open(out_dir / 'test/tiles' / key / (feature + '.tif')) as source:
                    prediction = source.read(1, window=win)
                valid = truth != 255
                if prediction.shape != expected_shape or np.any(prediction[valid] > 5):
                    raise ValueError('局部预测含未覆盖的有效像素或尺寸错误: {}/{}'.format(key, feature))
                filename = '{}_detail_{}.png'.format(feature, region['region'])
                title = '{} {} {}×{} 原生像素\n影像{} 行{} 列{}'.format(
                    feature, region['title'], region['width'], region['height'], key, region['row'], region['col'])
                plot_segmentation(rgb, truth, prediction, figure_dir / filename, title=title)
                figures.append({'feature_set': feature, 'region': region['region'],
                                'path': 'figures/' + filename, 'id': key,
                                'row': region['row'], 'col': region['col'],
                                'height': region['height'], 'width': region['width']})
            logging.info('DETAIL FIGURES %s tile=%s row=%s col=%s', region['region'], key, region['row'], region['col'])
    result = {'run_key': run_key, 'selected_feature_before_test': training['selected_feature'],
              'purpose': '仅定性分析原生分辨率局部区域，不参与模型选择或定量评价',
              'selection_inputs': '仅导出ID真值计数，所有模型共享同一组坐标',
              'window_policy': '512像素网格；边缘额外锚定末端以保持完整窗口；影像不足512时使用实际尺寸；无重采样',
              'tie_policy': '影像ID字典序、row升序、col升序；优先不同测试影像',
              'class_names': list(NAMES), 'regions': selected, 'figures': figures}
    write_json(out_dir / 'data/visualization_regions.json', result)
    with (out_dir / 'data/visualization_regions.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        fields = ['region', 'id', 'row', 'col', 'height', 'width', 'valid_pixels', 'invalid_pixels',
                  'selection_score', 'selection_rule', 'target_present'] + ['class_{}_pixels'.format(i) for i in range(6)]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for region in selected:
            row = {key: region[key] for key in fields if key in region}
            row.update({'class_{}_pixels'.format(i): count for i, count in enumerate(region['class_counts'])})
            writer.writerow(row)
    return result

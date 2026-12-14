"""固定种子的影像级训练抽样与有限验证抽样；测试集不在这里抽样。"""

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import rasterio
import tifffile
from rasterio.windows import Window

from .data import decode_labels, read_block, write_json
from .features import extract_features, feature_names


def _sample_valid_mask(root, record, coords, block):
    """仅在全像素审计发现无效像素时读取候选位置对应掩膜。"""
    if int(record.get('invalid_pixels', -1)) == 0:
        return np.ones(len(coords), dtype=bool)
    valid = np.zeros(len(coords), dtype=bool)
    keys = coords // block
    with rasterio.open(root / record['image']) as im, rasterio.open(root / record['label']) as lab:
        for row, col in np.unique(keys, axis=0):
            indices = np.flatnonzero(np.all(keys == (row, col), axis=1))
            r0, c0 = int(row * block), int(col * block)
            win = Window(c0, r0, min(block, im.width - c0), min(block, im.height - r0))
            mask = np.all(im.read_masks(window=win) > 0, axis=0)
            mask &= np.all(lab.read_masks(window=win) > 0, axis=0)
            pixels = im.read(window=win)
            mask &= np.all(np.isfinite(pixels), axis=0)
            valid[indices] = mask[coords[indices, 0] - r0, coords[indices, 1] - c0]
    return valid


def _labels_at(root, record, coords):
    """未压缩标签优先 mmap，仅读候选点；不整图展开 RGB→类别图。"""
    path = root / record['label']
    try:
        labels = tifffile.memmap(path)
    except ValueError:
        # 通用后备路径；每次最多读一幅标签，当前数据为可 mmap 的未压缩 RGB。
        with rasterio.open(path) as source:
            labels = np.moveaxis(source.read(), 0, -1)
    h, w = int(record['height']), int(record['width'])
    row, col = coords[:, 0], coords[:, 1]
    if labels.ndim == 3 and labels.shape[:2] == (h, w):
        sampled = labels[row, col, :].T[:, :, None]
    elif labels.ndim == 3 and labels.shape[1:] == (h, w):
        sampled = labels[:, row, col][:, :, None]
    elif labels.ndim == 2 and labels.shape == (h, w):
        sampled = labels[row, col][None, :, None]
    else:
        raise ValueError('标签布局与清单不一致: {}'.format(labels.shape))
    result = decode_labels(sampled, tile_id=record['id']).reshape(-1)
    del sampled, labels
    return result


def _coordinates(root, record, count, rng, block):
    h, w = int(record['height']), int(record['width'])
    flat = rng.choice(h * w, size=min(int(count), h * w), replace=False)
    coords = np.stack((flat // w, flat % w), axis=-1).astype(np.int32)
    coords = coords[_sample_valid_mask(root, record, coords, block)]
    if not len(coords):
        raise ValueError('影像 {} 的候选样本没有有效像素'.format(record['id']))
    labels = _labels_at(root, record, coords)
    return coords, labels


def _select(pool, indices):
    return {key: values[indices] for key, values in pool.items()}


def _class_counts(labels):
    return np.bincount(labels.astype(np.int64), minlength=6).astype(np.int64).tolist()


def _signature(records, split, settings):
    module_dir = Path(__file__).resolve().parent
    description = {
        'settings': settings,
        'split': {name: list(split[name]) for name in ('train', 'val', 'test')},
        'files': {record['id']: record.get('fingerprint') for record in records},
        'feature_names': feature_names('SVM-4', settings['multiscale']),
        'sampling_version': 2,
        'source_sha256': {
            name: hashlib.sha256((module_dir / name).read_bytes()).hexdigest()
            for name in ('features.py', 'sampling.py', 'data.py')
        },
    }
    raw = json.dumps(description, sort_keys=True, ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def build_samples(root, out, manifest, split, config):
    """保存六类均衡训练、普通训练控制和自然分布验证样本，返回 NPZ 路径。

    抽样先在整幅原始影像上产生不重复坐标；所有训练特征组共享相同像素。
    两种训练策略可以有交集，各自内部坐标严格无重复。验证来自独立影像，
    保持均匀空间抽样后的自然类别比例；全部有效测试像素由预测阶段处理。
    """
    root, out = Path(root).resolve(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    settings = {
        'train_samples': int(config.get('train_samples', 1800)),
        'validation_per_image': int(config.get('validation_per_image', 1200)),
        'candidate_per_image': int(config.get('candidate_per_image', 50000)),
        'seed': int(config.get('seed', 20261128)),
        'block': int(config.get('block', 608)),
        'glcm_cell': int(config.get('glcm_cell', 32)),
        'multiscale': config.get('multiscale', False),
        'glcm_levels': int(config.get('glcm_levels', 16)),
    }
    if settings['train_samples'] <= 0 or settings['train_samples'] % 6:
        raise ValueError('train_samples 必须为正的 6 的倍数，以保持精确六类均衡')
    if min(settings['validation_per_image'], settings['candidate_per_image']) < 1:
        raise ValueError('候选样本数和验证样本数必须为正')
    if settings['multiscale'] and settings['glcm_cell'] < 30:
        raise ValueError('Multiscale sampling requires 30 pixels of context')
    if settings['block'] % settings['glcm_cell']:
        raise ValueError('分块尺寸必须是 GLCM 单元尺寸的整数倍')
    ids = {name: set(split[name]) for name in ('train', 'val', 'test')}
    if any(ids[a] & ids[b] for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test'))):
        raise ValueError('训练、验证、测试影像编号交叉')
    records = manifest['records']
    by_id = {record['id']: record for record in records}
    if not ids['train'] or not ids['val'] or (ids['train'] | ids['val']) - set(by_id):
        raise ValueError('训练/验证划分为空或影像编号缺失')
    signature = _signature(records, split, settings)
    destination, metadata_path = out / 'samples.npz', out / 'sampling.json'
    if destination.exists() and metadata_path.exists():
        old = json.loads(metadata_path.read_text(encoding='utf-8'))
        if old.get('signature') == signature:
            logging.info('SAMPLES 使用参数和数据指纹相同的缓存 %s', destination)
            return destination
    rng = np.random.default_rng(settings['seed'])
    pools = {'coords': [], 'y': [], 'groups': []}
    with rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024, GDAL_NUM_THREADS='1'):
        for key in split['train']:
            coords, labels = _coordinates(root, by_id[key], settings['candidate_per_image'], rng, settings['block'])
            pools['coords'].append(coords)
            pools['y'].append(labels)
            pools['groups'].append(np.full(len(labels), key))
            logging.info('CANDIDATES %s n=%d classes=%s', key, len(labels), _class_counts(labels))
        pool = {key: np.concatenate(values, axis=0) for key, values in pools.items()}
        per_class = settings['train_samples'] // 6
        selected = []
        for cls in range(6):
            eligible = np.flatnonzero(pool['y'] == cls)
            if len(eligible) < per_class:
                raise ValueError('类别 {} 候选只有 {}，不足 {}；应增加候选数而非重复样本'.format(cls, len(eligible), per_class))
            selected.append(rng.choice(eligible, size=per_class, replace=False))
        balanced_indices = np.concatenate(selected)
        rng.shuffle(balanced_indices)
        uniform_indices = rng.choice(len(pool['y']), size=settings['train_samples'], replace=False)
        subsets = {'train': _select(pool, balanced_indices), 'uniform': _select(pool, uniform_indices)}
        candidate_counts = _class_counts(pool['y'])
        candidate_count = len(pool['y'])
        del pools, pool
        validation = {'coords': [], 'y': [], 'groups': []}
        for key in split['val']:
            coords, labels = _coordinates(root, by_id[key], settings['validation_per_image'], rng, settings['block'])
            validation['coords'].append(coords)
            validation['y'].append(labels)
            validation['groups'].append(np.full(len(labels), key))
        subsets['val'] = {key: np.concatenate(values, axis=0) for key, values in validation.items()}
        for values in subsets.values():
            values['X'] = np.empty((len(values['y']), len(feature_names('SVM-4', settings['multiscale']))), dtype=np.float32)
        # 同景的均衡与普通训练请求合并，同一坐标及同一物理块只提取一次。
        for key in list(split['train']) + list(split['val']):
            requests = []
            for name, values in subsets.items():
                indices = np.flatnonzero(values['groups'] == key)
                if len(indices):
                    requests.append((name, indices, values['coords'][indices]))
            if not requests:
                continue
            concatenated = np.concatenate([request[2] for request in requests], axis=0)
            coords, inverse = np.unique(concatenated, axis=0, return_inverse=True)
            feature_rows = np.empty((len(coords), len(feature_names('SVM-4', settings['multiscale']))), dtype=np.float32)
            keys = coords // settings['block']
            blocks = np.unique(keys, axis=0)
            with rasterio.open(root / by_id[key]['image']) as im:
                for row, col in blocks:
                    r0, c0 = int(row * settings['block']), int(col * settings['block'])
                    selected_rows = np.flatnonzero(np.all(keys == (row, col), axis=1))
                    win = Window(c0, r0, min(settings['block'], im.width - c0), min(settings['block'], im.height - r0))
                    image, valid, origin, crop = read_block(im, None, win, halo=settings['glcm_cell'])
                    local_coords = coords[selected_rows] - np.array(origin, dtype=np.int32)
                    if not np.all(valid[local_coords[:, 0], local_coords[:, 1]]):
                        raise ValueError('抽样有效掩膜在特征提取时发生变化: {}'.format(key))
                    # 物理块只读一次；只计算实际采样点所在纹理单元及其 halo。
                    # 32 对齐的 96×96 小窗与整图在目标单元上严格等价，
                    # 避免为一个采样点计算整块约 45 万个像素的 26 维特征。
                    cell = settings['glcm_cell']
                    sample_cells = coords[selected_rows] // cell
                    for cell_row, cell_col in np.unique(sample_cells, axis=0):
                        local_rows = np.flatnonzero(np.all(sample_cells == (cell_row, cell_col), axis=1))
                        output_rows = selected_rows[local_rows]
                        pr0, pc0 = max(0, int(cell_row * cell - cell)), max(0, int(cell_col * cell - cell))
                        pr1 = min(im.height, int((cell_row + 2) * cell))
                        pc1 = min(im.width, int((cell_col + 2) * cell))
                        patch = image[pr0 - origin[0]:pr1 - origin[0], pc0 - origin[1]:pc1 - origin[1]]
                        features = extract_features(patch, 'SVM-4', origin=(pr0, pc0),
                                                    glcm_cell=cell, glcm_levels=settings['glcm_levels'], multiscale=settings['multiscale'])
                        feature_coords = coords[output_rows] - np.array([pr0, pc0], dtype=np.int32)
                        feature_rows[output_rows] = features[feature_coords[:, 0], feature_coords[:, 1]]
            offset = 0
            for name, indices, _ in requests:
                subsets[name]['X'][indices] = feature_rows[inverse[offset:offset + len(indices)]]
                offset += len(indices)
            logging.info('FEATURE SAMPLES %s distinct_pixels=%d physical_blocks=%d', key, len(coords), len(blocks))
    arrays = {}
    summary = {}
    for name, values in subsets.items():
        if not np.isfinite(values['X']).all():
            raise ValueError('提取特征包含非有限值: {}'.format(name))
        combined = np.rec.fromarrays([values['groups'], values['coords'][:, 0], values['coords'][:, 1]])
        if len(np.unique(combined)) != len(values['y']):
            raise ValueError('抽样子集内部存在重复坐标: {}'.format(name))
        for field in ('X', 'y', 'groups', 'coords'):
            arrays['{}_{}'.format(field, name)] = values[field]
        arrays['ids_{}'.format(name)] = values['groups']
        groups, counts = np.unique(values['groups'], return_counts=True)
        summary[name] = {'n_samples': len(values['y']), 'class_counts': _class_counts(values['y']),
                         'image_counts': {str(group): int(count) for group, count in zip(groups, counts)},
                         'duplicate_coordinates': 0}
    temporary = out / 'samples.tmp.npz'
    np.savez_compressed(temporary, **arrays)
    temporary.replace(destination)
    write_json(metadata_path, {
        'signature': signature, 'settings': settings, 'feature_names': feature_names('SVM-4', settings['multiscale']),
        'candidate_n': candidate_count, 'candidate_class_counts': candidate_counts,
        'subsets': summary, 'test_sampling': 'none; 独立测试阶段必须覆盖全部有效像素',
        'coordinate_convention': '[row, col], zero-based original-image pixel coordinates',
        'sampling_method': '每景整幅均匀不放回候选；训练六类全局等额不放回；普通控制全局均匀不放回；验证每景整幅均匀不放回',
        'balanced_uniform_overlap_allowed': True,
        'feature_scaler_fitted': False,
        'feature_extraction': '608物理块只读一次；采样点所在GLCM单元及其32像素halo稀疏计算，与整图定义一致',
    })
    logging.info('SAMPLES saved %s counts=%s', destination, summary)
    return destination

"""只读标签颜色审计：全景固定步长采样，异常影像全幅精确颜色计数。

正常影像的全像素可解码性由 data.audit 验证；本模块不把采样称为完整
颜色普查。4_12/6_7 使用既定的影像专用解码规则，其他未知颜色报错。
"""
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
import tifffile

from . import data

STRIDE = 16
STRIP_ROWS = 400
QUANTILES = [0, .5, .95, .99, 1]
QUANTILE_NAMES = ["min", "q50", "q95", "q99", "max"]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fingerprint(path):
    info = Path(path).stat()
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns}


def _packed(rgb):
    rgb = np.asarray(rgb, dtype=np.uint32)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]


def _unpacked(keys):
    keys = np.asarray(keys, dtype=np.uint32)
    return np.stack(((keys >> 16) & 255, (keys >> 8) & 255, keys & 255), axis=-1).astype(np.uint8)


def _nearest(rgb):
    difference = np.asarray(rgb, dtype=np.int32)[:, None, :] - data.COLORS.astype(np.int32)[None, :, :]
    squared = np.sum(difference * difference, axis=-1)
    order = np.argsort(squared, axis=-1, kind="stable")
    first = np.take_along_axis(squared, order[:, :1], axis=1)[:, 0]
    second = np.take_along_axis(squared, order[:, 1:2], axis=1)[:, 0]
    return order[:, 0], np.sqrt(first.astype(np.float64)), np.sqrt(second.astype(np.float64))


def _weighted_quantiles(values, counts):
    """按完整像素频次取经验分位数，与早期诊断的左侧累计秩定义一致。"""
    values, counts = np.asarray(values), np.asarray(counts, dtype=np.int64)
    if values.ndim != 1 or values.shape != counts.shape or not len(values) or np.any(counts <= 0):
        raise ValueError("分位数需要正频次的一维颜色统计")
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(counts[order], dtype=np.int64)
    indices = np.searchsorted(cumulative, np.asarray(QUANTILES) * cumulative[-1], side="left")
    return {name: float(values[order[index]]) for name, index in zip(QUANTILE_NAMES, indices)}


def _decoded_counts(rgb, counts, tile_id):
    """调用生产解码器验证所有实际有效颜色，绝不对未知影像全局最近色。"""
    rgb, counts = np.asarray(rgb, dtype=np.uint8), np.asarray(counts, dtype=np.int64)
    if not len(rgb):
        return np.zeros(6, dtype=np.int64)
    decoded = data.decode_labels(rgb.T[:, :, None], tile_id=tile_id).reshape(-1)
    result = np.zeros(6, dtype=np.int64)
    np.add.at(result, decoded, counts)
    return result


@contextmanager
def _rgb_reader(path, height, width):
    """未压缩 TIFF 使用显式只读 mmap；其他 TIFF 采用有界窗口后备读取。"""
    mapped = None
    try:
        mapped = tifffile.memmap(path, mode="r")
    except (ValueError, OSError):
        pass
    if mapped is not None:
        if mapped.dtype != np.uint8:
            raise ValueError("RGB 标签必须为 uint8: {}".format(path))
        if mapped.shape[:2] == (height, width) and mapped.ndim == 3 and mapped.shape[2] in (3, 4):
            read = lambda first, last, step=1: np.asarray(mapped[first:last:step, ::step, :3])
        elif mapped.ndim == 3 and mapped.shape[0] in (3, 4) and mapped.shape[1:] == (height, width):
            read = lambda first, last, step=1: np.moveaxis(np.asarray(mapped[:3, first:last:step, ::step]), 0, -1)
        else:
            raise ValueError("RGB 标签尺寸/布局与 manifest 不符: {} {}".format(path, mapped.shape))
        try:
            yield read
        finally:
            # 调用方仅保留复制的小样本，不让视图延长原始文件的映射生命周期。
            del read
            mapped._mmap.close()
        return
    with rasterio.open(path) as source:
        if source.count not in (3, 4) or source.dtypes[0] != "uint8" or (source.height, source.width) != (height, width):
            raise ValueError("RGB 标签尺寸/通道与 manifest 不符: {}".format(path))
        def read(first, last, step=1):
            # 非 mmap TIFF 每次最多读取 400 行；固定采样步长以原图坐标为准。
            strips = []
            for start in range(first, last, STRIP_ROWS):
                end = min(last, start + STRIP_ROWS)
                pixels = source.read([1, 2, 3], window=Window(0, start, width, end - start))
                offset = (first - start) % step
                strips.append(np.moveaxis(pixels[:, offset::step, ::step], 0, -1))
            return np.concatenate(strips, axis=0)
        yield read


def _add_histogram(counter, keys):
    unique, counts = np.unique(keys, return_counts=True)
    counter.update({int(key): int(count) for key, count in zip(unique, counts)})


def _full_histogram(read, root, record):
    height, width = int(record["height"]), int(record["width"])
    histogram, valid_histogram = Counter(), Counter()
    has_invalid = int(record.get("invalid_pixels", 0)) != 0
    image = label = None
    try:
        if has_invalid:
            image = rasterio.open(root / record["image"])
            label = rasterio.open(root / record["label"])
        for first in range(0, height, STRIP_ROWS):
            last = min(height, first + STRIP_ROWS)
            keys = _packed(read(first, last))
            _add_histogram(histogram, keys)
            if has_invalid:
                window = Window(0, first, width, last - first)
                valid = np.all(image.read_masks(window=window) > 0, axis=0)
                valid &= np.all(label.read_masks(window=window) > 0, axis=0)
                valid &= np.all(np.isfinite(image.read(window=window)), axis=0)
                _add_histogram(valid_histogram, keys[valid])
    finally:
        if image is not None:
            image.close()
        if label is not None:
            label.close()
    if not has_invalid:
        valid_histogram = histogram
    keys = np.array(sorted(histogram), dtype=np.uint32)
    counts = np.array([histogram[int(key)] for key in keys], dtype=np.int64)
    valid_counts = np.array([valid_histogram[int(key)] for key in keys], dtype=np.int64)
    if int(counts.sum()) != height * width:
        raise AssertionError("颜色频次未覆盖完整标签: " + record["id"])
    return _unpacked(keys), counts, valid_counts


def _metadata(path):
    names = {"Compression", "PhotometricInterpretation", "Software", "DateTime", "BitsPerSample",
             "ImageWidth", "ImageLength", "SamplesPerPixel"}
    with tifffile.TiffFile(path) as source:
        return {tag.name: str(tag.value)[:800] for tag in source.pages[0].tags.values() if tag.name in names}


def inspect_labels(data_dir):
    """读取成功审计后的 manifest，保存可复现的原始颜色分析，返回 JSON 字典。

    缓存同时绑定所有标签的 size/mtime、manifest、生产解码器和本模块源码。
    旧版临时脚本产生且没有这些键的 JSON 一律重新扫描。
    """
    data_dir = Path(data_dir).resolve()
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    root, records = Path(manifest["root"]).resolve(), manifest["records"]
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("manifest 缺少影像或存在重复编号")
    for record in records:
        audited = record.get("fingerprint", {}).get("label")
        if audited is not None and audited != _fingerprint(root / record["label"]):
            raise ValueError(record["id"] + " 原始标签已变化，须先重新运行data.audit")
    signature = {"manifest_sha256": _sha(manifest_path), "decoder_sha256": _sha(data.__file__),
                 "analysis_source_sha256": _sha(__file__), "sampling_stride": STRIDE,
                 "source_labels": [{"id": r["id"], "path": str((root / r["label"]).resolve()),
                                    **_fingerprint(root / r["label"])} for r in records]}
    output = data_dir / "label_anomaly_analysis.json"
    if output.exists():
        old = json.loads(output.read_text(encoding="utf-8-sig"))
        cached_histograms = old.get("histogram_fingerprints", {})
        if (old.get("cache_signature") == signature and
                all((data_dir / name).exists() and _fingerprint(data_dir / name) == value
                    for name, value in cached_histograms.items()) and
                all(r.get("histogram_file") in cached_histograms for r in old.get("anomalies", []))):
            logging.info("LABEL ANALYSIS 使用源码与全部源标签指纹一致的缓存")
            return old

    palette_keys = set(int(key) for key in _packed(data.COLORS))
    result = {"palette_rgb": data.COLORS.tolist(), "class_order": list(data.NAMES), "sampling_stride": STRIDE,
              "cache_signature": signature, "sampled_tiles": [], "anomalies": [], "histogram_fingerprints": {},
              "scan_description": "每景原始RGB标签固定步长采样；样本非标准色或既定异常影像全幅400行分带精确计数。",
              "source_coverage": {"normal_tiles": "颜色频次仅为stride16样本；全像素合法性另由data.audit检查。",
                                  "anomalous_tiles": "完整原始RGB像素频次；共同有效像素颜色由生产解码器全部验证。",
                                  "all_tile_full_validity_source": "成功生成manifest.json的data.audit，不把本模块采样称为全幅颜色普查。"}}
    for record in records:
        tile_id, path = record["id"], root / record["label"]
        if record.get("label_encoding") != "RGB":
            raise ValueError("当前原始颜色审计要求RGB标签；整数标签应使用data.audit的明确0..5检查: " + tile_id)
        height, width = int(record["height"]), int(record["width"])
        with _rgb_reader(path, height, width) as read:
            sample = np.array(read(0, height, STRIDE), copy=True)
            sample_keys, inverse, sample_counts = np.unique(_packed(sample), return_inverse=True, return_counts=True)
            sample_rgb = _unpacked(sample_keys)
            chosen, first, second = _nearest(sample_rgb)
            canonical = np.array([int(key) in palette_keys for key in sample_keys])
            item = {"id": tile_id, "sample_pixels": int(sample_counts.sum()),
                    "sample_unique_rgb_colors": len(sample_keys),
                    "sample_exact_canonical_fraction": float(sample_counts[canonical].sum() / sample_counts.sum()),
                    "sample_nearest_rgb_distance_quantiles": np.quantile(first[inverse], QUANTILES).tolist(),
                    "sample_rgb_frequencies": [{"rgb": color.tolist(), "count": int(count)}
                                               for color, count in zip(sample_rgb, sample_counts)],
                    "coverage": "raw_label_sample_only", "full_color_scan": False}
            result["sampled_tiles"].append(item)
            needs_full = not canonical.all() or tile_id in ("4_12", "6_7")
            if not needs_full:
                # 生产解码器仍校验样本；正常影像的其余像素由已成功的data.audit负责。
                _decoded_counts(sample_rgb, sample_counts, tile_id)
                continue
            rgb, counts, valid_counts = _full_histogram(read, root, record)
            item["full_color_scan"] = True
        chosen, first, second = _nearest(rgb)
        keys = _packed(rgb)
        canonical = np.array([int(key) in palette_keys for key in keys])
        valid = valid_counts > 0
        decoded_counts = _decoded_counts(rgb[valid], valid_counts[valid], tile_id)
        if decoded_counts.tolist() != record["class_counts"]:
            raise ValueError(tile_id + " 全幅颜色解码计数与manifest不一致，须重新审计")
        if canonical.all():
            continue
        total = int(counts.sum())
        top = np.argsort(counts, kind="stable")[-30:][::-1]
        margin = second - first
        histogram_name = tile_id + "_nonstandard_rgb_histogram.npz"
        temporary = data_dir / (tile_id + "_nonstandard_rgb_histogram.tmp.npz")
        np.savez_compressed(temporary, rgb=rgb, counts=counts, valid_counts=valid_counts)
        temporary.replace(data_dir / histogram_name)
        anomaly = {"id": tile_id, "path": str(path.resolve()), "shape": [height, width, 3], "dtype": "uint8",
                   "metadata": _metadata(path), "total_pixels": total, "unique_rgb_colors": len(rgb),
                   "exact_canonical_pixels": int(counts[canonical].sum()),
                   "exact_canonical_fraction": float(counts[canonical].sum() / total),
                   "noncanonical_pixels": int(counts[~canonical].sum()),
                   "noncanonical_valid_pixels": int(valid_counts[~canonical].sum()),
                   "top_colors": [{"rgb": rgb[i].tolist(), "count": int(counts[i]),
                                   "nearest_class_id": int(chosen[i]), "rgb_distance": float(first[i])} for i in top],
                   "nearest_rgb_distance_quantiles": _weighted_quantiles(first, counts),
                   "nearest_margin_quantiles": _weighted_quantiles(margin, counts),
                   "nearest_class_counts": [int(counts[chosen == c].sum()) for c in range(6)],
                   "decoded_valid_class_counts": decoded_counts.tolist(),
                   "rgb_distance_threshold_counts": {str(t): int(counts[first <= t].sum()) for t in (8,16,32,48,64,80,96,128)},
                   "nearest_tie_pixels": int(counts[first == second].sum()),
                   "nearest_margin_below32_pixels": int(counts[margin < 32].sum()),
                   "nearest_margin_below128_pixels": int(counts[margin < 128].sum()),
                   "histogram_file": histogram_name,
                   "coverage": "all_raw_label_pixels; decoder_validation_on_all_common_valid_colors",
                   "valid_decoder_check": "passed_against_production_decoder_and_manifest_counts"}
        if tile_id == "4_12":
            # 独立报告保守阈值的实际证据，且不放宽生产解码器规则。
            nonstandard_valid = valid & ~canonical
            if np.any(first[nonstandard_valid] > 80) or np.any(margin[nonstandard_valid] < 128):
                raise ValueError("4_12 颜色超出既定距离80/间隔128，拒绝形成最终协议")
            anomaly["applied_policy"] = {"action": "retain_with_tile_specific_nearest_official_palette",
                                          "max_distance": 80, "min_second_minus_first_distance": 128,
                                          "affected_pixels": int(valid_counts[nonstandard_valid].sum())}
        elif tile_id == "6_7":
            alias = np.all(rgb == np.array([252, 255, 0], dtype=np.uint8), axis=1)
            if np.any(valid & ~canonical & ~alias):
                raise ValueError("6_7 发现显式汽车别名之外的未知颜色")
            anomaly["applied_policy"] = {"action": "retain_with_explicit_alias", "rgb": [252,255,0],
                                          "class_id": 4, "affected_pixels": int(valid_counts[alias].sum())}
        else:
            anomaly["applied_policy"] = {"action": "retain_only_common_valid_official_colors",
                                          "invalid_noncanonical_pixels": int(counts[~canonical].sum())}
        result["anomalies"].append(anomaly)
        result["histogram_fingerprints"][histogram_name] = _fingerprint(data_dir / histogram_name)
        logging.info("LABEL ANALYSIS %s full_pixels=%d colors=%d noncanonical=%d", tile_id, total,
                     len(rgb), anomaly["noncanonical_pixels"])

    n_pairs = int(manifest.get("n_pairs", len(records)))
    if n_pairs != len(records):
        raise ValueError("manifest n_pairs 与 records 数量不符")
    result["sample_exact_tiles"] = [r["id"] for r in result["sampled_tiles"] if r["sample_exact_canonical_fraction"] == 1]
    result["anomalous_tile_ids"] = [r["id"] for r in result["anomalies"]]
    result["required_exact_color_aliases"] = [dict(rgb=[252,255,0], class_id=4, class_name=data.NAMES[4],
        tile_ids=[r["id"]], pixels=r["applied_policy"]["affected_pixels"]) for r in result["anomalies"] if r["id"] == "6_7"]
    result["final_decision"] = {"status": "validated_against_current_manifest_and_production_decoder",
                                "retain_original_tile_count": n_pairs, "excluded_tile_ids": [],
                                "all_models_requirement": "三模型使用相同已验证解码、共同有效掩膜和当前manifest/split；原文件不修改。",
                                "uncertainty": "颜色编码恢复并非人工地物重标注，未取得提供方对恢复语义的独立确认。"}
    for anomaly in result["anomalies"]:
        result["final_decision"][anomaly["id"]] = anomaly["applied_policy"]
    temporary_json = data_dir / "label_anomaly_analysis.tmp.json"
    data.write_json(temporary_json, result)
    temporary_json.replace(output)
    return result

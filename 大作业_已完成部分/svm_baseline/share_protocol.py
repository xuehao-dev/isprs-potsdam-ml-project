"""导出三模型共享的标签与协议，并按同一口径评价外部预测。

示例：
  python share_protocol.py export-labels
  python share_protocol.py evaluate --pred-dir YOUR_PREDICTIONS --pattern '{id}.tif'
  python share_protocol.py evaluate --pred-dir outputs/test/tiles --pattern '{id}/SVM-4.tif'
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import rasterio

from svm_pipeline import data
from svm_pipeline.metrics import confusion_from_arrays, save_metrics


HERE = Path(__file__).resolve().parent


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fingerprint(path):
    stat = Path(path).stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _load_context(data_dir):
    data_dir = Path(data_dir).resolve()
    manifest_path = data_dir / "manifest.json"
    split_path = data_dir / "split.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split = json.loads(split_path.read_text(encoding="utf-8"))
    records = {item["id"]: item for item in manifest["records"]}
    if len(records) != len(manifest["records"]):
        raise ValueError("manifest 存在重复影像编号")
    if any(re.fullmatch(r"\d+_\d+", key) is None for key in records):
        raise ValueError("manifest 影像编号应为数字_数字")
    groups = [set(split[key]) for key in ("train", "val", "test")]
    if any(len(split[key]) != len(set(split[key])) for key in ("train", "val", "test")):
        raise ValueError("划分包含重复编号")
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError("训练、验证、测试划分发生交叉")
    if set.union(*groups) != set(records):
        raise ValueError("划分与 manifest 影像清单不一致")
    split_sha = _sha(split_path)
    expected_sha_path = data_dir / "split.sha256"
    if expected_sha_path.exists() and expected_sha_path.read_text(encoding="ascii").strip() != split_sha:
        raise ValueError("split.json 与 split.sha256 不一致，拒绝使用未同步的划分")
    root = Path(manifest["root"]).resolve()
    return data_dir, root, manifest, split, records, split_sha


def _source_fingerprint(root, record):
    return {name: _fingerprint(root / record[name]) for name in ("image", "label")}


def _export_paths(label_dir, tile_id):
    return label_dir / (tile_id + ".tif"), label_dir / (tile_id + ".complete.json")


def _cache_metadata(root, record, decoder_sha):
    return {"id": record["id"], "source_fingerprint": _source_fingerprint(root, record),
            "data_py_sha256": decoder_sha, "expected_class_counts": record["class_counts"],
            "height": record["height"], "width": record["width"]}


def _usable_export(label_dir, root, record, decoder_sha):
    raster, receipt = _export_paths(label_dir, record["id"])
    if not raster.exists() or not receipt.exists():
        return None
    try:
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        expected = _cache_metadata(root, record, decoder_sha)
        if not all(saved.get(key) == value for key, value in expected.items()):
            return None
        if saved.get("complete") is not True or saved.get("output_fingerprint") != _fingerprint(raster):
            return None
        return raster
    except (OSError, ValueError, KeyError):
        return None


def _write_protocol(data_dir, manifest, split, split_sha, decoder_sha, label_dir):
    counts = {}
    byid = {item["id"]: item for item in manifest["records"]}
    for name in ("train", "val", "test"):
        class_counts = np.sum([byid[key]["class_counts"] for key in split[name]], axis=0, dtype=np.int64)
        invalid = sum(int(byid[key]["invalid_pixels"]) for key in split[name])
        counts[name] = {"image_ids": split[name], "n_images": len(split[name]),
                        "class_counts": class_counts.tolist(), "valid_pixels": int(class_counts.sum()),
                        "invalid_pixels": invalid}
    protocol = {
        "protocol_version": 1, "split_unit": "original_image", "seed": split.get("seed"),
        "split_file": str(data_dir / "split.json"), "split_sha256": split_sha,
        "manifest_sha256": _sha(data_dir / "manifest.json"), "data_py_sha256": decoder_sha,
        "required_for_all_models": [
            "SVM、Transformer、自研网络使用同一 split.json，禁止原始影像跨子集。",
            "采用下列相同六类编码及解码规则，不合并类别，红色是有效背景类别5。",
            "标准化、筛选、PCA、抽样模型仅用训练数据拟合；测试集不能选择模型或超参数。",
            "测试所有原始影像的全部有效像素；保留真实类别分布，不抽样测试像素。",
            "从全测试集累计的6×6混淆矩阵计算指标，不平均各影像指标代替全幅指标。"
        ],
        "class_names": data.NAMES, "class_ids": list(range(6)), "official_rgb_palette": data.COLORS.tolist(),
        "label_encoding": "uint8 单通道 0..5，255 仅作共同有效掩膜外的忽略值",
        "label_directory": str(label_dir), "label_filename_pattern": "{id}.tif",
        "label_rules": {
            "default": "只接受官方RGB六色或明确0..5整数编码，未知颜色报错。",
            "6_7": {"exact_alias_rgb": [252, 255, 0], "class_id": 4, "affected_pixels": 246304},
            "4_12": {"method": "最近官方RGB调色板欧氏距离，仅该图启用", "max_distance": 80,
                       "min_second_minus_first_distance": 128,
                       "audit_max_distance": 70.44146506142529,
                       "audit_min_second_minus_first_distance": 151.0918281475188,
                       "affected_pixels": 36000000,
                       "decision": "保留全部38景；全幅颜色簇可无歧义解码，所有模型共享该确定性规则。"}
        },
        "valid_pixel_rule": "影像所有波段mask有效且有限，标签mask有效且按上述规则可解码；否则共同忽略255。所有地物边界保留。",
        "prediction_requirement": "逐原始影像完整尺寸、单通道整数0..5；每个有效真值像素都必须有预测。禁止将预测255或NoData当作可排除的测试像素。",
        "confusion_orientation": "行是真值，列是预测；六类顺序固定",
        "metrics": {"zero_division": 0, "macro_average_classes": list(range(6)),
                    "oa": "sum(TP)/N", "kappa": "(OA-pe)/(1-pe)，pe=sum(true_count*pred_count)/N^2",
                    "precision": "TP/(TP+FP)", "recall": "TP/(TP+FN)",
                    "f1": "2TP/(2TP+FP+FN)", "iou": "TP/(TP+FP+FN)",
                    "macro_f1": "六类F1算术平均，缺失/未定义类别按0参与",
                    "miou": "六类IoU算术平均，缺失/未定义类别按0参与",
                    "undefined_kappa": "置0并记录kappa_defined=false；不得静默解释为有效Kappa"},
        "subset_statistics": counts,
        "total_valid_pixels": sum(value["valid_pixels"] for value in counts.values()),
        "source_data_unchanged": True,
        "fingerprint_note": "源文件与输出缓存使用size+mtime_ns；解码实现、划分与manifest使用SHA256。"
    }
    data.write_json(data_dir / "protocol.json", protocol)
    return protocol


def export_labels(args):
    data_dir, root, manifest, split, records, split_sha = _load_context(args.data_dir)
    label_dir = Path(args.label_dir).resolve() if args.label_dir else data_dir / "labels_id"
    source_dirs = {(root / item[key]).resolve().parent for item in records.values() for key in ("image", "label")}
    if any(label_dir == folder or folder in label_dir.parents for folder in source_dirs):
        raise ValueError("导出目录不得位于原始影像或标签目录内")
    label_dir.mkdir(parents=True, exist_ok=True)
    decoder_sha = _sha(data.__file__)
    exported = []
    with rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024, GDAL_NUM_THREADS="1"):
        for tile_id, record in records.items():
            raster_path, receipt_path = _export_paths(label_dir, tile_id)
            cached = _usable_export(label_dir, root, record, decoder_sha)
            if cached is not None:
                print("CACHE", tile_id, flush=True)
                exported.append(str(cached))
                continue
            metadata = _cache_metadata(root, record, decoder_sha)
            counts = np.zeros(6, dtype=np.int64)
            invalid = 0
            temporary = raster_path.with_name(raster_path.stem + ".partial.tif")
            with rasterio.open(root / record["image"]) as image, rasterio.open(root / record["label"]) as label:
                if (image.height, image.width) != (record["height"], record["width"]):
                    raise ValueError(tile_id + " 源影像尺寸已变化，请重新审计")
                profile = dict(driver="GTiff", height=image.height, width=image.width, count=1,
                               dtype="uint8", nodata=255, crs=image.crs, transform=image.transform,
                               compress="deflate", predictor=2, tiled=True, blockxsize=256,
                               blockysize=256, BIGTIFF="IF_SAFER")
                with rasterio.open(temporary, "w", **profile) as output:
                    output.write_colormap(1, {i: tuple(int(v) for v in color) for i, color in enumerate(data.COLORS)})
                    output.set_band_description(1, "ISPRS six classes 0..5; ignore=255")
                    for window in data.windows(image.height, image.width, block=args.block):
                        _, truth, _, _ = data.read_block(image, label, window)
                        output.write(truth, 1, window=window)
                        valid = truth != 255
                        counts += np.bincount(truth[valid], minlength=6)
                        invalid += int((~valid).sum())
            if counts.tolist() != record["class_counts"] or invalid != int(record["invalid_pixels"]):
                raise ValueError(tile_id + " 导出类别计数与全像素审计不一致；未发布该导出文件")
            temporary.replace(raster_path)
            metadata.update(complete=True, class_counts=counts.tolist(), invalid_pixels=invalid,
                            output_fingerprint=_fingerprint(raster_path))
            data.write_json(receipt_path, metadata)
            exported.append(str(raster_path))
            print("EXPORTED", tile_id, counts.tolist(), "invalid=" + str(invalid), flush=True)
    protocol = _write_protocol(data_dir, manifest, split, split_sha, decoder_sha, label_dir)
    print("COMPLETE", len(exported), "labels; valid_pixels=" + str(protocol["total_valid_pixels"]), flush=True)


def _prediction_path(pred_dir, pattern, tile_id):
    if "{id}" not in pattern:
        raise ValueError("--pattern 必须包含 {id}，以逐影像严格匹配")
    path = pred_dir / pattern.format(id=tile_id)
    if not path.exists() and pattern == "{id}.tif":
        alternate = pred_dir / ("top_potsdam_" + tile_id + "_pred.tif")
        if alternate.exists():
            path = alternate
    if not path.exists():
        raise FileNotFoundError("缺少完整预测影像: " + str(path))
    return path


def evaluate(args):
    data_dir, root, manifest, split, records, split_sha = _load_context(args.data_dir)
    label_dir = Path(args.label_dir).resolve() if args.label_dir else data_dir / "labels_id"
    decoder_sha = _sha(data.__file__)
    pred_dir = Path(args.pred_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    total_cm = np.zeros((6, 6), dtype=np.int64)
    per_tile = []
    expected_total = sum(sum(records[tile_id]["class_counts"]) for tile_id in split[args.subset])
    for tile_id in split[args.subset]:
        record = records[tile_id]
        prediction_path = _prediction_path(pred_dir, args.pattern, tile_id)
        exported_truth = _usable_export(label_dir, root, record, decoder_sha)
        tile_cm = np.zeros((6, 6), dtype=np.int64)
        truth_counts = np.zeros(6, dtype=np.int64)
        with rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024, GDAL_NUM_THREADS="1"):
            with rasterio.open(prediction_path) as prediction, rasterio.open(root / record["image"]) as image:
                if prediction.count != 1 or not np.issubdtype(np.dtype(prediction.dtypes[0]), np.integer):
                    raise ValueError(str(prediction_path) + " 必须为单通道整数预测，不接受RGB或概率图")
                if (prediction.height, prediction.width) != (record["height"], record["width"]):
                    raise ValueError(str(prediction_path) + " 必须覆盖原始影像的完整尺寸，不能仅提供裁剪区域")
                if prediction.crs is not None or not prediction.transform.is_identity:
                    if prediction.crs != image.crs or not prediction.transform.almost_equals(image.transform):
                        raise ValueError(str(prediction_path) + " 预测地理网格与原影像不同，禁止静默重采样")
                with rasterio.open(exported_truth or root / record["label"]) as label:
                    for window in data.windows(image.height, image.width, block=args.block):
                        if exported_truth is not None:
                            truth = label.read(1, window=window)
                        else:
                            _, truth, _, _ = data.read_block(image, label, window)
                        predicted = prediction.read(1, window=window)
                        # 不使用预测文件的 NoData 掩膜来剔除错误或漏报像素。
                        tile_cm += confusion_from_arrays(truth, predicted)
                        truth_counts += np.bincount(truth[truth != 255], minlength=6)
        if truth_counts.tolist() != record["class_counts"] or int(tile_cm.sum()) != int(sum(record["class_counts"])):
            raise ValueError(tile_id + " 未恰好评价全部有效像素，或标签与审计记录不一致")
        total_cm += tile_cm
        per_tile.append({"id": tile_id, "prediction": str(prediction_path),
                         "valid_pixels": int(tile_cm.sum()), "truth_source": str(exported_truth) if exported_truth else "original_shared_decoder"})
        print("EVALUATED", tile_id, int(tile_cm.sum()), flush=True)
    if int(total_cm.sum()) != int(expected_total):
        raise ValueError("子集评价像素数与审计统计不一致")
    metrics = save_metrics(total_cm, output_dir, args.subset)
    data.write_json(output_dir / (args.subset + "_evaluation_protocol.json"), {
        "subset": args.subset, "split_sha256": split_sha, "data_py_sha256": decoder_sha,
        "all_valid_pixels_evaluated": True, "expected_valid_pixels": int(expected_total),
        "prediction_pattern": args.pattern, "tiles": per_tile})
    print(json.dumps({key: metrics[key] for key in ("oa", "kappa", "macro_f1", "miou", "total_valid_pixels")}, ensure_ascii=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [("export-labels", "导出全分辨率共享0..5标签和协议"), ("evaluate", "评价其他模型的全幅整数标签预测")]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--data-dir", default=str(HERE / "outputs/data"))
        command.add_argument("--label-dir", default=None)
        command.add_argument("--block", type=int, default=608)
        if name == "evaluate":
            command.add_argument("--pred-dir", required=True)
            command.add_argument("--pattern", default="{id}.tif")
            command.add_argument("--subset", choices=["train", "val", "test"], default="test")
            command.add_argument("--output-dir", default=str(HERE / "outputs/shared_evaluation"))
        command.set_defaults(func=export_labels if name == "export-labels" else evaluate)
    args = parser.parse_args(argv)
    if args.block <= 0:
        parser.error("--block 必须为正整数")
    args.func(args)


if __name__ == "__main__":
    main()

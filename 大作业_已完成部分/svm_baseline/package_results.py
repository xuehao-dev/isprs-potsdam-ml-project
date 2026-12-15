"""校验全部真实实验完成后，创建含 SHA256 清单的课程交付 ZIP。

仅收集代码、配置、说明、测试及 outputs 中的真实结果；不收集原始数据集、
环境目录、临时/QA 文件和已有交付包。未完成四组全测试像素覆盖时拒绝打包。
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
import rasterio

from svm_pipeline.metrics import metrics_from_confusion


HERE = Path(__file__).resolve().parent
FEATURE_SETS = ["SVM-1", "SVM-2", "SVM-3", "SVM-4"]
EXCLUDED_PARTS = {".venv", "venv", ".git", "__pycache__", ".pytest_cache", "tmp",
                  "temp", "deliverables", "qa_visualization", "visualization_qa"}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _stat(path):
    stat = Path(path).stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def verify_complete(project):
    """验证模型选择冻结、逐景与全测试覆盖、全部导出标签及缓存来源。"""
    outputs = project / "outputs"
    manifest = _read(outputs / "data/manifest.json")
    split = _read(outputs / "data/split.json")
    train = _read(outputs / "training/summary.json")
    test = _read(outputs / "test/summary.json")
    protocol = _read(outputs / "test/test_protocol.json")
    shared = _read(outputs / "data/protocol.json")
    byid = {record["id"]: record for record in manifest["records"]}
    if len(byid) != 38 or int(manifest["n_pairs"]) != 38:
        raise ValueError("当前约定应导出全部38景；数据数量改变时应重新检查并记录协议")
    groups = [set(split[key]) for key in ("train", "val", "test")]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)) or set.union(*groups) != set(byid):
        raise ValueError("划分交叉或未恰好覆盖38景")
    expected = sum(sum(byid[key]["class_counts"]) for key in split["test"])
    if expected != 216000000:
        raise ValueError("当前六景完整测试应为216,000,000有效像素，不能将部分测试当作完成")
    split_sha = _sha(outputs / "data/split.json")
    if shared["split_sha256"] != split_sha:
        raise ValueError("共享协议与最终划分SHA256不一致")
    if set(test["full_test_images"]) != set(split["test"]):
        raise ValueError("测试结果没有覆盖统一划分的全部测试影像")
    if test["selected_feature"] != train["selected_feature"] or protocol["selected_feature_before_test"] != train["selected_feature"]:
        raise ValueError("最终选择不等于测试前冻结的验证选择")
    if test["run_key"] != protocol["run_key"]:
        raise ValueError("测试协议和汇总不是同一运行")
    rows = {row["feature_set"]: row for row in test["rows"]}
    if set(rows) != set(FEATURE_SETS):
        raise ValueError("必须包含SVM-1至SVM-4四组完整结果")
    # 将磁盘中的完整预测与在线统计做独立核对后才能交付。
    raster_recheck = _read(outputs / 'test/raster_recheck.json')
    rechecked = {row['feature_set']: row for row in raster_recheck.get('rows', [])}
    if set(rechecked) != set(FEATURE_SETS):
        raise ValueError('须先运行 finish_results.py，独立复算全部24幅预测TIFF')
    for feature,row in rechecked.items():
        if row.get('valid_pixels') != expected or row.get('confusion_identical') is not True or row.get('all_metrics_identical') is not True:
            raise ValueError(feature+' 磁盘预测独立复核未通过')
    report_path = outputs / 'report/SVM实验报告初稿.md'
    if report_path.stat().st_mtime_ns < (outputs / 'test/summary.json').stat().st_mtime_ns:
        raise ValueError('报告早于完整测试汇总，请先重新生成报告')
    cumulative = {feature: np.zeros((6, 6), dtype=np.int64) for feature in FEATURE_SETS}
    decoder_sha = _sha(project / "svm_pipeline/data.py")
    root = Path(manifest["root"])
    for tile_id, record in byid.items():
        label_path = outputs / "data/labels_id" / (tile_id + ".tif")
        receipt = _read(label_path.with_suffix(".complete.json"))
        if receipt.get("complete") is not True or receipt.get("data_py_sha256") != decoder_sha:
            raise ValueError(tile_id + " 导出标签未完成或解码实现已变化")
        if receipt.get("output_fingerprint") != _stat(label_path):
            raise ValueError(tile_id + " 导出标签已变化")
        sources = {key: _stat(root / record[key]) for key in ("image", "label")}
        if receipt.get("source_fingerprint") != sources:
            raise ValueError(tile_id + " 标签导出后源文件已变化")
        if receipt.get("class_counts") != record["class_counts"]:
            raise ValueError(tile_id + " 标签计数与审计不一致")
        with rasterio.open(label_path) as label:
            if (label.height, label.width, label.count, label.dtypes[0]) != (record["height"], record["width"], 1, "uint8"):
                raise ValueError(tile_id + " 导出标签尺寸/编码错误")
    for tile_id in split["test"]:
        record = byid[tile_id]
        folder = outputs / "test/tiles" / tile_id
        completion = _read(folder / "complete.json")
        if completion["run_key"] != test["run_key"]:
            raise ValueError(tile_id + " 测试分景来自不同运行")
        for feature in FEATURE_SETS:
            cm = np.asarray(completion["confusion"][feature], dtype=np.int64)
            if cm.shape != (6, 6) or np.any(cm < 0) or cm.sum(axis=1).tolist() != record["class_counts"]:
                raise ValueError(tile_id + "/" + feature + " 未恰好覆盖全幅六类真值")
            cumulative[feature] += cm
            with rasterio.open(folder / (feature + ".tif")) as pred:
                if (pred.height, pred.width, pred.count, pred.dtypes[0]) != (record["height"], record["width"], 1, "uint8"):
                    raise ValueError(tile_id + "/" + feature + " 预测尺寸/编码错误")
    for feature in FEATURE_SETS:
        if int(rows[feature]["total_valid_pixels"]) != expected or int(cumulative[feature].sum()) != expected:
            raise ValueError(feature + " 全测试有效像素覆盖不足")
        metrics = _read(outputs / "test" / (feature + "_metrics.json"))
        recomputed = metrics_from_confusion(cumulative[feature])
        if int(metrics["total_valid_pixels"]) != expected:
            raise ValueError(feature + " 指标文件有效像素覆盖不足")
        for key in ("oa", "kappa", "macro_f1", "miou"):
            if not np.isclose(float(metrics[key]), float(rows[feature][key]), rtol=0, atol=1e-14):
                raise ValueError(feature + " 汇总与指标文件不一致: " + key)
            if not np.isclose(float(recomputed[key]), float(rows[feature][key]), rtol=0, atol=1e-14):
                raise ValueError(feature + " 指标与逐景累计混淆矩阵重算不一致: " + key)
    return {"status": "complete", "source_tile_count": len(byid),
            "subset_image_counts": {key: len(split[key]) for key in ("train", "val", "test")},
            "all_exported_label_count": len(byid), "test_valid_pixels_per_feature": expected,
            "feature_sets": FEATURE_SETS, "selected_feature_before_test": train["selected_feature"],
            "split_sha256": split_sha, "data_py_sha256": decoder_sha, "test_run_key": test["run_key"],
            "test_all_four_features_pixel_predictions": expected * len(FEATURE_SETS),
            "completeness_checks": ["38 shared labels and original source fingerprints",
                                    "disjoint shared split", "same model selected before test",
                                    "all six full-resolution test tiles for every feature set",
                                    "per-tile truth class counts and aggregate 216m counts",
                                    "summary metrics agree with metric JSON and recomputed cumulative confusion"]}


def _collect(project):
    files = []
    for path in project.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(project)
        if any(part.lower() in EXCLUDED_PARTS for part in relative.parts):
            continue
        if path.name in ("delivery_manifest.json", "SHA256SUMS.txt") or path.suffix.lower() in (".zip", ".pyc", ".partial"):
            continue
        first = relative.parts[0]
        if first in ("svm_pipeline", "tests"):
            keep = path.suffix.lower() == ".py"
        elif first in ("configs", "docs", "outputs"):
            keep = True
        elif len(relative.parts) == 1:
            keep = path.suffix.lower() in (".py", ".json") or path.name.lower().startswith(("readme", "requirements"))
        else:
            keep = False
        if not keep:
            continue
        if path.suffix.lower() in (".tif", ".tiff"):
            posix = relative.as_posix()
            label = re.fullmatch(r"outputs/data/labels_id/\d+_\d+\.tif", posix)
            pred = re.fullmatch(r"outputs/test/tiles/\d+_\d+/SVM-[1-4]\.tif", posix)
            if label is None and pred is None:
                raise ValueError("拒绝将原始或未识别TIFF加入交付: " + posix)
        files.append(path)
    return sorted(files, key=lambda path: path.relative_to(project).as_posix())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=str(HERE))
    parser.add_argument("--archive", default=None)
    parser.add_argument("--check-only", action="store_true", help="只验证完成条件，不创建清单或ZIP")
    args = parser.parse_args(argv)
    project = Path(args.project).resolve()
    provenance = verify_complete(project)
    if args.check_only:
        print(json.dumps(provenance, ensure_ascii=False, indent=2))
        return
    archive = Path(args.archive).resolve() if args.archive else project / "outputs/deliverables/svm_baseline_complete.zip"
    temporary_archive = archive.with_suffix(archive.suffix + ".partial")
    if archive.exists() or temporary_archive.exists():
        raise FileExistsError("不覆盖已有交付包或未完成归档，请指定新的--archive: " + str(archive))
    files = _collect(project)
    entries = [{"path": path.relative_to(project).as_posix(), "bytes": path.stat().st_size, "sha256": _sha(path)} for path in files]
    delivery_path = project / "outputs/delivery_manifest.json"
    _write(delivery_path, {"artifact": "Potsdam六分类SVC完整真实实验", "provenance": provenance,
                           "included_file_count_before_manifests": len(entries),
                           "included_bytes_before_manifests": sum(item["bytes"] for item in entries),
                           "hash_algorithm": "SHA256", "hash_read_strategy": "streaming 1MiB blocks",
                           "excluded": sorted(EXCLUDED_PARTS) + ["original dataset TIFF", "existing ZIP archives"],
                           "files": entries, "source_files_modified_by_packaging": False,
                           "validation_scope": "逐景完成记录和栅格元数据验证；真实指标由完整预测流程生成。归档SHA256可核验所交付文件。"})
    sums_path = project / "outputs/SHA256SUMS.txt"
    hashes = [(item["sha256"], item["path"]) for item in entries]
    hashes.append((_sha(delivery_path), delivery_path.relative_to(project).as_posix()))
    sums_path.write_text("".join(sha + "  " + path + "\n" for sha, path in hashes), encoding="utf-8")
    files.extend([delivery_path, sums_path])
    archive.parent.mkdir(parents=True, exist_ok=True)
    # 压缩过的栅格、图像、NPZ模型直接存储，避免无意义的再次压缩。
    compressed_extensions = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".npz", ".joblib"}
    with temporary_archive.open("xb") as handle:
        with zipfile.ZipFile(handle, "w", allowZip64=True) as bundle:
            for path in files:
                compression = zipfile.ZIP_STORED if path.suffix.lower() in compressed_extensions else zipfile.ZIP_DEFLATED
                bundle.write(path, arcname="svm_baseline/" + path.relative_to(project).as_posix(),
                             compress_type=compression, compresslevel=4 if compression == zipfile.ZIP_DEFLATED else None)
    temporary_archive.rename(archive)
    digest = _sha(archive)
    archive.with_suffix(archive.suffix + ".sha256").write_text(digest + "  " + archive.name + "\n", encoding="utf-8")
    print(json.dumps({"archive": str(archive), "bytes": archive.stat().st_size, "files": len(files), "sha256": digest}, ensure_ascii=False))


if __name__ == "__main__":
    main()

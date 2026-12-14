"""真实 SVC 的完整推断、精确 RGBIR 去重与断点恢复必须等价。

所有影像、模型和故障注入均位于 pytest 临时目录；不读取课程原始影像。
"""
import hashlib
import json
import logging

import joblib
import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from svm_pipeline import prediction
from svm_pipeline.data import COLORS, windows, write_json
from svm_pipeline.features import FEATURE_SETS, extract_features, feature_names
from svm_pipeline.metrics import confusion_from_arrays, metrics_from_confusion


def _fingerprint(path):
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_full_prediction_dedup_and_checkpoint_resume(tmp_path, monkeypatch, caplog):
    """前10块保持完成，后6块写255模拟中断；恢复只计算后6块并重现全部结果。"""
    caplog.set_level(logging.INFO)
    root = tmp_path / "fixture"
    root.mkdir()
    out = root / "outputs"
    (out / "training").mkdir(parents=True)
    (out / "samples").mkdir()
    tile_id = "2_10"
    image_path = root / ("top_potsdam_" + tile_id + "_RGBIR.tif")
    label_path = root / ("top_potsdam_" + tile_id + "_label.tif")
    rows, cols = np.indices((128, 128))
    truth = ((rows // 16 + 2 * (cols // 16)) % 6).astype(np.uint8)
    prototypes = np.array([[50, 80, 100, 130], [200, 60, 70, 80],
                           [60, 170, 80, 200], [20, 100, 50, 220],
                           [220, 230, 210, 60], [90, 70, 30, 80]], dtype=np.int16)
    rng = np.random.default_rng(20261128)
    noise = rng.integers(-4, 5, size=(32, 4), dtype=np.int16)
    image = (prototypes[truth] + noise[(rows % 4) * 8 + cols % 8]).astype(np.uint8)
    # 同一光谱有大量空间重复，去重分支确实有实际工作可省。
    assert len(np.unique(image.reshape(-1, 4), axis=0)) < image.shape[0] * image.shape[1] // 4
    profile = dict(driver="GTiff", height=128, width=128, dtype="uint8",
                   transform=from_origin(100, 200, .05, .05), crs="EPSG:32633")
    with rasterio.open(image_path, "w", count=4, **profile) as raster:
        raster.write(np.moveaxis(image, -1, 0))
        raster.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.undefined)
    with rasterio.open(label_path, "w", count=3, photometric="RGB", **profile) as raster:
        raster.write(np.moveaxis(COLORS[truth], -1, 0))
    original_hashes = {_file.name: _sha(_file) for _file in (image_path, label_path)}
    full_features = extract_features(image, "SVM-4")
    flattened = full_features.reshape(-1, full_features.shape[-1])
    flat_truth = truth.reshape(-1)
    selected = np.concatenate([rng.choice(np.flatnonzero(flat_truth == cls), 32, replace=False)
                               for cls in range(6)])
    validation = np.setdiff1d(np.arange(len(flat_truth)), selected)[:128]
    np.savez_compressed(out / "samples/samples.npz", X_train=flattened[selected], X_val=flattened[validation])
    models = {}
    with threadpool_limits(limits=1):
        for feature in FEATURE_SETS:
            dimensions = len(feature_names(feature))
            model = Pipeline([("constant", VarianceThreshold()), ("scale", StandardScaler()),
                              ("svc", SVC(kernel="rbf", C=3, gamma="scale", random_state=20261128))])
            model.fit(flattened[selected, :dimensions], flat_truth[selected])
            models[feature] = model
            joblib.dump(model, out / "training" / (feature + ".joblib"))
    write_json(out / "training/summary.json", {
        "selected_feature": "SVM-4", "selection_rule": "synthetic fixture only; no model selection experiment"})
    class_counts = np.bincount(flat_truth, minlength=6).tolist()
    record = {"id": tile_id, "image": image_path.name, "label": label_path.name,
              "height": 128, "width": 128, "class_counts": class_counts, "invalid_pixels": 0,
              "fingerprint": {"image": _fingerprint(image_path), "label": _fingerprint(label_path)}}
    manifest = {"records": [record]}
    split = {"train": [], "val": [], "test": [tile_id]}
    config = {"seed": 20261128, "block": 32, "halo": 32, "glcm_cell": 32, "glcm_levels": 16,
              "jobs": 2, "inference_engine": "vectorized_svc", "inference_batch_size": 256,
              "inference_audit_per_block": 64}
    # 该测试检查数值与恢复，不做重复的论文图排版测试。
    for name in ("plot_confusion", "plot_class_metrics", "plot_feature_comparison", "plot_segmentation"):
        monkeypatch.setattr(prediction, name, lambda *args, **kwargs: None)
    first = prediction.evaluate_test(root, out, manifest, split, config)
    folder = out / "test/tiles" / tile_id
    saved = {}
    for feature in FEATURE_SETS:
        with rasterio.open(folder / (feature + ".tif")) as raster:
            saved[feature] = raster.read(1)
        # 同时验证四组分块特征与完整影像特征；SVM1/2还覆盖光谱去重还原。
        with threadpool_limits(limits=1):
            expected = models[feature].predict(flattened[:, :len(feature_names(feature))]).reshape(truth.shape)
        np.testing.assert_array_equal(saved[feature], expected)
        assert not np.any(saved[feature] == 255)
    first_rows = {row["feature_set"]: row for row in first["rows"]}
    complete = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
    all_windows = list(windows(128, 128, 32))
    assert len(all_windows) == 16
    first_ten_confusion = {feature: np.zeros((6, 6), dtype=np.int64) for feature in FEATURE_SETS}
    for window in all_windows[:10]:
        r, c, h, w = map(int, (window.row_off, window.col_off, window.height, window.width))
        for feature in FEATURE_SETS:
            first_ten_confusion[feature] += confusion_from_arrays(truth[r:r+h, c:c+w], saved[feature][r:r+h, c:c+w])
    # 故障只注入 tmp_path 内的测试产物；从不删除或覆盖课程源数据。
    stamp = folder / "complete.json"
    assert tmp_path.resolve() in stamp.resolve().parents
    stamp.unlink()
    for feature in FEATURE_SETS:
        with rasterio.open(folder / (feature + ".tif"), "r+") as raster:
            for window in all_windows[10:]:
                raster.write(np.full((int(window.height), int(window.width)), 255, dtype=np.uint8), 1, window=window)
    write_json(folder / "checkpoint.json", {
        "run_key": complete["run_key"], "next_block": 10,
        "confusion": {feature: cm.tolist() for feature, cm in first_ten_confusion.items()},
        "elapsed_seconds": 0.0})
    extraction_calls = []
    real_extract = prediction.extract_features

    def counted_extract(*args, **kwargs):
        extraction_calls.append(args[0].shape)
        return real_extract(*args, **kwargs)

    monkeypatch.setattr(prediction, "extract_features", counted_extract)
    caplog.clear()
    second = prediction.evaluate_test(root, out, manifest, split, config)
    assert "CHECKPOINT RESUME 2_10 next_block=10" in caplog.text
    assert len(extraction_calls) == 6
    assert first["run_key"] == second["run_key"]
    for row in second["rows"]:
        feature = row["feature_set"]
        with rasterio.open(folder / (feature + ".tif")) as raster:
            restored = raster.read(1)
        np.testing.assert_array_equal(restored, saved[feature])
        assert row["total_valid_pixels"] == 128 * 128
        expected_cm = confusion_from_arrays(truth, restored)
        actual_complete = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
        np.testing.assert_array_equal(actual_complete["confusion"][feature], expected_cm)
        recalculated = metrics_from_confusion(expected_cm)
        for metric in ("oa", "kappa", "macro_f1", "miou"):
            assert row[metric] == first_rows[feature][metric] == recalculated[metric]
    assert json.loads((folder / "checkpoint.json").read_text(encoding="utf-8"))["next_block"] == 16
    assert {_file.name: _sha(_file) for _file in (image_path, label_path)} == original_hashes

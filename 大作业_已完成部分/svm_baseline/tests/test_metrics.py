"""核查全幅混淆矩阵累计、缺失类别口径和大图计数安全性。"""

import json

import numpy as np
import pytest

from svm_pipeline.metrics import confusion_from_arrays, metrics_from_confusion, save_metrics


def test_confusion_valid_mask_and_ignore():
    truth = np.array([[0, 1, 255], [2, 5, 4]])
    pred = np.array([[0, 2, 255], [2, 1, 4]])
    valid = np.array([[True, True, True], [True, False, True]])
    cm = confusion_from_arrays(truth, pred, valid)
    assert cm.dtype == np.int64
    assert cm.shape == (6, 6)
    assert cm.sum() == 4
    assert cm[0, 0] == cm[1, 2] == cm[2, 2] == cm[4, 4] == 1


@pytest.mark.parametrize("truth,pred", [([6], [0]), ([0], [255]), ([0.5], [0]), ([0], [np.nan])])
def test_bad_selected_codes_rejected(truth, pred):
    with pytest.raises(ValueError):
        confusion_from_arrays(truth, pred)


def test_known_metrics_fixed_six_and_kappa():
    cm = np.zeros((6, 6), dtype=np.int64)
    cm[:2, :2] = [[8, 2], [1, 9]]
    result = metrics_from_confusion(cm)
    assert result["oa"] == pytest.approx(.85)
    assert result["kappa"] == pytest.approx(.7)
    assert result["per_class"][0]["precision"] == pytest.approx(8 / 9)
    assert result["per_class"][0]["recall"] == pytest.approx(.8)
    assert result["per_class"][0]["f1"] == pytest.approx(16 / 19)
    assert result["per_class"][0]["iou"] == pytest.approx(8 / 11)
    assert result["macro_f1"] == pytest.approx((16 / 19 + 18 / 21) / 6)
    assert result["miou"] == pytest.approx((8 / 11 + 9 / 12) / 6)
    assert result["absent_class_ids"] == [2, 3, 4, 5]
    assert result["per_class"][5]["iou_defined"] is False
    assert result["present_class_macro_f1"] == pytest.approx((16 / 19 + 18 / 21) / 2)


def test_false_positive_for_absent_class_still_counted():
    cm = np.zeros((6, 6), dtype=np.int64)
    cm[0, 0] = 2; cm[0, 5] = 1
    result = metrics_from_confusion(cm)
    assert result["per_class"][5]["absent_in_truth"] is True
    assert result["per_class"][5]["iou_defined"] is True
    assert result["per_class"][5]["precision"] == 0
    assert result["miou"] == pytest.approx((2 / 3) / 6)


def test_huge_counts_do_not_overflow_and_empty_is_explicit():
    cm = np.eye(6, dtype=np.int64) * 1_000_000_000
    result = metrics_from_confusion(cm)
    assert result["kappa"] == pytest.approx(1.)
    empty = metrics_from_confusion(np.zeros((6, 6), dtype=np.int64))
    assert empty["total_valid_pixels"] == 0
    assert empty["kappa_defined"] is False
    assert empty["macro_f1"] == 0


def test_save_roundtrip(tmp_path):
    cm = np.eye(6, dtype=np.int64)
    result = save_metrics(cm, tmp_path, "test")
    loaded = json.loads((tmp_path / "test_metrics.json").read_text(encoding="utf-8"))
    assert loaded == result
    assert (tmp_path / "test_per_class.csv").exists()
    assert (tmp_path / "test_confusion.csv").exists()

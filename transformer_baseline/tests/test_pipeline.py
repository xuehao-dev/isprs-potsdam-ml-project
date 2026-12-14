"""Transformer 基线核心单元测试：验证协议一致性、指标与 SVM 完全等价、4通道模型与滑窗覆盖。"""

import PIL.Image  # noqa: F401

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO_ROOT / "大作业_李京已完成部分/svm_baseline"))

from transformer_pipeline.dataset import compute_grid_positions, make_blend_window, normalize_rgbir
from transformer_pipeline.metrics import confusion_from_arrays, metrics_from_confusion
from transformer_pipeline.model import SegFormerRGBIR
from transformer_pipeline.protocol import load_shared_protocol
from svm_pipeline import metrics as svm_metrics


def test_metrics_identical_to_svm():
    """验证 Transformer 评价函数与李京 svm_pipeline/metrics.py 在随机混淆矩阵上逐项完全一致。"""
    rng = np.random.default_rng(20261128)
    y_true = rng.integers(0, 6, size=(128, 128), dtype=np.uint8)
    y_pred = rng.integers(0, 6, size=(128, 128), dtype=np.uint8)
    y_true[0:5, 0:5] = 255  # 模拟忽略像素

    cm_tf = confusion_from_arrays(y_true, y_pred)
    cm_svm = svm_metrics.confusion_from_arrays(y_true, y_pred)
    assert np.array_equal(cm_tf, cm_svm)

    m_tf = metrics_from_confusion(cm_tf)
    m_svm = svm_metrics.metrics_from_confusion(cm_svm)
    for key in ("oa", "kappa", "macro_f1", "miou", "macro_precision", "macro_recall", "total_valid_pixels"):
        assert np.isclose(m_tf[key], m_svm[key], rtol=0, atol=1e-14), f"Mismatch on {key}"
    for a, b in zip(m_tf["per_class"], m_svm["per_class"]):
        for k in ("precision", "recall", "f1", "iou", "support", "predicted"):
            assert np.isclose(a[k], b[k], rtol=0, atol=1e-14)


def test_segformer_rgbir_4ch_forward():
    """验证 4 通道 RGBIR SegFormer 前向传播尺寸正确且第 4 通道已正确初始化。"""
    model = SegFormerRGBIR(in_channels=4, num_classes=6, load_pretrained=False)
    conv = model.net.segformer.encoder.patch_embeddings[0].proj
    assert conv.in_channels == 4
    assert torch.allclose(conv.weight[:, 3:4], conv.weight[:, :3].mean(dim=1, keepdim=True), atol=1e-6)

    x = torch.randn(2, 4, 128, 128)
    out = model(x)
    assert out.shape == (2, 6, 128, 128)


def test_sliding_window_full_coverage():
    """验证 6000×6000 影像的滑窗网格与加权窗严格覆盖每一个像素且权重严格为正。"""
    h, w, cs, stride = 6000, 6000, 512, 256
    ys = compute_grid_positions(h, cs, stride)
    xs = compute_grid_positions(w, cs, stride)
    assert ys[0] == 0 and ys[-1] == h - cs
    assert xs[0] == 0 and xs[-1] == w - cs

    cov = np.zeros((h, w), dtype=np.int32)
    for y in ys:
        for x in xs:
            cov[y : y + cs, x : x + cs] += 1
    assert cov.min() >= 1

    win = make_blend_window(cs)
    assert win.shape == (cs, cs)
    assert win.min() >= 0.01 and np.isclose(win.max(), 1.0, atol=1e-5)


def test_normalize_rgbir_shape():
    patch = np.full((64, 64, 4), 128, dtype=np.uint8)
    out = normalize_rgbir(patch, np.array([0.5] * 4, dtype=np.float32), np.array([0.25] * 4, dtype=np.float32))
    assert out.shape == (4, 64, 64)
    assert out.dtype == np.float32


def test_shared_protocol_verified():
    """验证共享 split.json、split.sha256 及 38 景影像-标签对校验通过。"""
    ctx = load_shared_protocol(REPO_ROOT)
    assert len(ctx["split"]["train"]) == 26
    assert len(ctx["split"]["val"]) == 6
    assert len(ctx["split"]["test"]) == 6
    assert len(ctx["tile_paths"]) == 38

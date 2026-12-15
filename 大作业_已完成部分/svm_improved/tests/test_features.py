"""验证光谱公式、真实 GLCM 和分块一致性，而非仅检查实现路径。"""

import numpy as np
import pytest

from svm_pipeline.features import extract_features, feature_indices, feature_names


def test_zero_denominators_and_indices():
    image = np.array([[[0, 0, 0, 0], [51, 102, 0, 153]]], dtype=np.uint8)
    features = extract_features(image, "SVM-2")
    assert np.isfinite(features).all()
    np.testing.assert_allclose(features[0, 0, 4:], 0)
    np.testing.assert_allclose(features[0, 1, 4:], [0.5, -0.2], atol=1e-6)
    assert [len(feature_names(s)) for s in ("SVM-1", "SVM-2", "SVM-3", "SVM-4")] == [4, 6, 22, 44]
    assert feature_indices("SVM-3") == list(range(22))


def test_uniform_texture_known_properties():
    image = np.full((64, 64, 4), 128, dtype=np.uint8)
    features = extract_features(image)
    np.testing.assert_allclose(features[..., 22:26], np.broadcast_to([0, 1, 1, 1], (64, 64, 4)))
    np.testing.assert_allclose(features[..., 10:14], 0, atol=3e-4)
    np.testing.assert_allclose(features[..., 18:22], 0, atol=3e-4)


def test_glcm_checkerboard_analytic_properties():
    # 两方向的共生矩阵只有 (0,15)、(15,0)，各占 1/2。
    values = ((np.indices((32, 32)).sum(axis=0) % 2) * 255).astype(np.uint8)
    image = np.repeat(values[..., None], 4, axis=2)
    features = extract_features(image)
    np.testing.assert_allclose(features[16, 16, 22:26], [225, 1 / 226, np.sqrt(0.5), -1], atol=1e-6)


def test_halo_tiling_matches_whole_image():
    random = np.random.RandomState(42)
    image = random.randint(0, 256, (157, 171, 4), dtype=np.uint8)
    whole = extract_features(image)
    tile_size, halo = 64, 32
    tiled = np.empty_like(whole)
    for row in range(0, image.shape[0], tile_size):
        for col in range(0, image.shape[1], tile_size):
            r1, c1 = min(row + tile_size, image.shape[0]), min(col + tile_size, image.shape[1])
            r0_read, c0_read = max(0, row - halo), max(0, col - halo)
            r1_read, c1_read = min(image.shape[0], r1 + halo), min(image.shape[1], c1 + halo)
            local = extract_features(image[r0_read:r1_read, c0_read:c1_read], origin=(r0_read, c0_read))
            tiled[row:r1, col:c1] = local[row-r0_read:r1-r0_read, col-c0_read:c1-c0_read]
    np.testing.assert_allclose(tiled, whole, atol=1e-6)


def test_unaligned_glcm_origin_rejected():
    with pytest.raises(ValueError, match="aligned"):
        extract_features(np.zeros((32, 32, 4), dtype=np.uint8), origin=(1, 0))

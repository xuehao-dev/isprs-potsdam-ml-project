"""异常标签规则必须局限于已审计影像，不能全局放宽。"""
import numpy as np
import pytest

from svm_pipeline.data import COLORS, decode_labels


def _rgb(*colors):
    return np.moveaxis(np.asarray(colors, dtype=np.uint8)[None, ...], -1, 0)


def test_canonical_palette_fixed_six_red_is_background():
    decoded = decode_labels(_rgb(*COLORS))
    assert decoded.tolist() == [[0, 1, 2, 3, 4, 5]]
    assert decoded[0, -1] == 5


def test_car_alias_only_on_audited_6_7():
    pixel = _rgb([252, 255, 0])
    assert decode_labels(pixel, tile_id="6_7").item() == 4
    for tile_id in (None, "2_10"):
        with pytest.raises(ValueError):
            decode_labels(pixel, tile_id=tile_id)


def test_4_12_bounded_palette_only_for_audited_tile():
    colors = _rgb([9, 222, 221], [225, 227, 227], [4, 4, 216])
    assert decode_labels(colors, tile_id="4_12").tolist() == [[2, 0, 1]]
    for tile_id in (None, "6_7", "4_11"):
        with pytest.raises(ValueError):
            decode_labels(colors, tile_id=tile_id)


@pytest.mark.parametrize("color", [[128, 128, 128], [70, 255, 255]])
def test_4_12_distance_and_ambiguity_guards(color):
    # 灰色超出80距离；[70,255,255]距青色70，但第二近差仅115，小于128。
    with pytest.raises(ValueError):
        decode_labels(_rgb(color), tile_id="4_12")


def test_unexpected_color_raises_and_explicit_invalid_mask_is_respected():
    pixels = _rgb([255, 0, 0], [1, 2, 3])
    with pytest.raises(ValueError):
        decode_labels(pixels)
    result = decode_labels(pixels, valid=np.array([[True, False]]))
    assert result.tolist() == [[5, 255]]


def test_integer_labels_keep_six_classes():
    assert decode_labels(np.arange(6, dtype=np.uint8).reshape(1, 1, 6)).tolist() == [[0, 1, 2, 3, 4, 5]]
    with pytest.raises(ValueError):
        decode_labels(np.array([[[6]]], dtype=np.uint8))

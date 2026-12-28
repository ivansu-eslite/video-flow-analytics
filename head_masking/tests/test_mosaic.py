"""馬賽克只改到該改的地方，而且真的遮得住。

遮法的數值（橢圓、6×6、放大 25%、小框填灰）是定案，改掉任何一個都要讓這裡變紅。
"""

import numpy as np
import pytest

from head_masking.services.mosaic import (
    Rect,
    expand_box,
    mask_frame,
    mosaic_ellipse,
    split_planes,
)

W, H = 200, 120


def _image(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (H * 3 // 2, W), dtype=np.uint8)


def _ellipse(width: int, height: int, rect: Rect) -> np.ndarray:
    """獨立算一次：像素中心落在 `rect` 內切橢圓裡的位置。"""
    ys, xs = np.mgrid[0:height, 0:width] + 0.5
    cx, cy = (rect.x1 + rect.x2) / 2, (rect.y1 + rect.y2) / 2
    rx, ry = (rect.x2 - rect.x1) / 2, (rect.y2 - rect.y1) / 2
    return ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2 <= 1


def _box(*xyxy) -> np.ndarray:
    return np.array([xyxy], dtype=np.float32)


@pytest.mark.parametrize("pixel_format", ["nv12", "yuv420p"])
def test_pixels_outside_the_ellipse_do_not_change(pixel_format):
    image = _image()
    before = image.copy()
    rect = Rect(40, 20, 100, 92)

    mosaic_ellipse(split_planes(image, pixel_format), rect)

    old, new = split_planes(before, pixel_format), split_planes(image, pixel_format)
    inside = _ellipse(W, H, rect)
    assert np.array_equal(old.luma[~inside], new.luma[~inside])
    assert (old.luma[inside] != new.luma[inside]).mean() > 0.9
    half = _ellipse(W // 2, H // 2, Rect(*(v // 2 for v in rect)))
    for a, b in zip(old.chroma, new.chroma, strict=True):
        assert np.array_equal(a[~half], b[~half])
        assert (a[half] != b[half]).mean() > 0.9


def test_each_head_becomes_six_by_six_blocks():
    image = _image()
    rect = Rect(20, 12, 80, 72)  # 60×60，每塊剛好 10×10

    mosaic_ellipse(split_planes(image, "nv12"), rect)

    blocks = image[12:72, 20:80].reshape(6, 10, 6, 10).swapaxes(1, 2)
    centre = blocks[1:5, 1:5].reshape(16, -1)  # 中間 4×4 塊整塊都在橢圓裡
    assert (centre == centre[:, :1]).all()
    assert len(np.unique(centre[:, 0])) > 1


def test_both_pixel_formats_give_the_same_picture():
    """顯示卡解出 nv12、CPU 解出 yuv420p，遮完的畫面要一樣。"""
    planar = _image()
    nv12 = planar.copy()
    u, v = split_planes(planar, "yuv420p").chroma
    split_planes(nv12, "nv12").chroma[0][:] = np.dstack([u, v])

    boxes = [_box(33.3, 21.7, 71.2, 80.9), _box(150, 60, 153, 64)]
    for image, name in ((planar, "yuv420p"), (nv12, "nv12")):
        mask_frame(split_planes(image, name), boxes)

    a, b = split_planes(planar, "yuv420p"), split_planes(nv12, "nv12")
    assert np.array_equal(a.luma, b.luma)
    assert np.array_equal(np.dstack(a.chroma), b.chroma[0])


def test_unknown_pixel_format_is_rejected():
    with pytest.raises(ValueError, match="p010le"):
        split_planes(_image(), "p010le")


def test_box_grows_by_a_quarter_around_its_centre():
    assert expand_box(np.array([80, 40, 120, 80]), W, H) == Rect(74, 34, 126, 86)
    # 40 → 50：兩側各 5，75 往外對齊到 74、125 到 126


def test_a_head_cut_by_the_edge_keeps_its_centre():
    """頭被左緣切掉一半：最靠邊那一欄要跟中間一樣遮得高，不能因為裁切而縮小。"""
    image = _image()
    before = image.copy()
    rect = expand_box(np.array([0, 30, 40, 90]), W, H)
    assert rect == Rect(-6, 22, 46, 98)

    mosaic_ellipse(split_planes(image, "nv12"), rect)

    inside = _ellipse(W, H, rect)
    changed = image[:H] != before[:H]
    assert not changed[~inside].any()
    assert changed[inside].mean() > 0.9
    assert expand_box(np.array([200, 50, 200, 60]), W, H) is None


@pytest.mark.parametrize("box", [(150, 80, 200, 120), (0, 0, 200, 120), (-9, -9, 5, 5)])
def test_boxes_over_any_edge_are_masked(box):
    image = _image()
    before = image.copy()
    rect = expand_box(np.array(box), W, H)

    mosaic_ellipse(split_planes(image, "yuv420p"), rect)

    inside = _ellipse(W, H, rect)
    assert not (image[:H] != before[:H])[~inside].any()
    assert (image[:H] != before[:H])[inside].mean() > 0.9


def test_a_tiny_head_is_filled_with_gray():
    """4 個像素切成 6×6 等於原樣，看得出原本的顏色。"""
    image = _image()
    planes = split_planes(image, "nv12")
    rect = expand_box(np.array([100.5, 50.5, 103.5, 53.5]), W, H)
    assert rect == Rect(100, 50, 104, 54)

    mosaic_ellipse(planes, rect)

    assert (planes.luma[51:53, 101:103] == 128).all()
    assert (planes.chroma[0][25:27, 50:52] == 128).all()


def test_a_six_pixel_head_is_filled_with_gray():
    """剛好 6×6 時一格就是一個像素，切了等於沒切。"""
    image = _image()
    planes = split_planes(image, "nv12")

    mosaic_ellipse(planes, expand_box(np.array([100, 60, 103, 63]), W, H))

    assert (planes.luma[60:62, 100:102] == 128).all()


def test_every_box_in_the_history_is_masked():
    image = _image()
    before = image.copy()
    boxes = [_box(10, 10, 30, 30), np.zeros((0, 4), np.float32), _box(150, 80, 170, 100)]

    mask_frame(split_planes(image, "nv12"), boxes)

    assert (image[18:22, 18:22] != before[18:22, 18:22]).any()
    assert (image[88:92, 158:162] != before[88:92, 158:162]).any()

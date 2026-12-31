"""要遮哪些位置：遮法的數值（放大 25%、補前 3 格、小框填灰）是定案，改掉任何一個都要變紅。

畫得對不對要有顯示卡才能驗，在 `test_gpu.py`。
"""

import numpy as np
import pytest

from head_masking.services.mosaic import box_table, expand_boxes, plan_rects

W, H = 200, 120


def _expand(*xyxy) -> list[list[int]]:
    return expand_boxes(np.array([xyxy], np.float32), W, H).tolist()


def test_box_grows_by_a_quarter_around_its_centre():
    # 40 → 50：兩側各 5，75 往外對齊到 74、125 到 126
    assert _expand(80, 40, 120, 80) == [[74, 34, 126, 86]]


def test_a_head_cut_by_the_edge_keeps_its_centre():
    """不裁進畫面：裁了的話橢圓中心往內偏，靠邊那側會露出來。"""
    assert _expand(0, 30, 40, 90) == [[-6, 22, 46, 98]]


@pytest.mark.parametrize(
    "outside", [(200, 50, 200, 60), (-30, 50, -20, 60), (50, 130, 60, 140), (50, -30, 60, -20)]
)
def test_boxes_entirely_off_screen_are_dropped(outside):
    assert _expand(*outside) == []


def test_each_frame_also_masks_the_previous_three():
    """框只出現在第 2 格：第 2～5 格遮，第 6 格不遮；第 0、1 格不能提早遮。"""
    box, none = np.array([[80, 40, 120, 80]], np.float32), np.zeros((0, 4), np.float32)

    rects = plan_rects([none, none, box, none, none, none, none], W, H)

    assert [len(r) for r in rects] == [0, 0, 1, 1, 1, 1, 0]


def test_newer_boxes_come_last():
    """重疊的地方由最後一個矩形決定顏色，順序要由舊到新。"""
    old, new = (np.array([[x, 40, x + 40, 80]], np.float32) for x in (80, 90))

    rects = plan_rects([old, new], W, H)

    assert rects[1].tolist() == [[74, 34, 126, 86], [84, 34, 136, 86]]


def test_box_table_splits_frames_and_skips_what_is_off_screen():
    """每格的起點與列數、像素數算錯，顯示卡就會漏畫或畫到別的框。"""
    rects = [
        np.array([[-6, 22, 46, 98], [180, 100, 220, 140]]),
        np.zeros((0, 4), np.int64),
        np.array([[10, 10, 20, 30]]),
    ]

    table = box_table(rects, W, H)

    assert table.start.tolist() == [0, 2, 2, 3]
    assert table.rows.tolist() == [76 + 20, 0, 20]
    assert table.pixels.tolist() == [46 * 76 + 20 * 20, 0, 10 * 20]
    # 最後兩欄是同一格裡排在前面的框共佔幾列、幾個像素，每格從 0 算起
    assert table.boxes[:, 5:].tolist() == [[0, 0], [76, 46 * 76], [0, 0]]


@pytest.mark.parametrize(
    ("rect", "gray"),
    [
        ((100, 60, 106, 66), True),  # 剛好 6×6：一格就是一個像素，切了等於沒切
        ((100, 60, 108, 68), False),
        ((100, 60, 140, 66), True),
        ((-40, 60, 4, 100), True),  # 只露出 4 個像素寬
    ],
)
def test_tiny_heads_are_filled_with_gray(rect, gray):
    assert box_table([np.array([rect])], W, H).boxes[0, 4] == gray


def test_a_video_without_any_head():
    table = box_table(plan_rects([np.zeros((0, 4), np.float32)] * 3, W, H), W, H)

    assert table.start.tolist() == [0, 0, 0, 0]
    assert len(table.boxes) == 0

"""資料不齊的影片要在開工前擋下，不能當成「沒有人頭」照做。"""

import polars as pl
import pytest
from conftest import HEIGHT, WIDTH, head_rows, write_heads

from head_masking.services.head_boxes import (
    HeadBoxesError,
    HeadBoxesMissingError,
    load_segment_heads,
    recorded_segments,
    require_columns,
)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "head_boxes.parquet"


def test_boxes_are_grouped_by_frame(path):
    boxes = {1: [(1, 2, 3, 4), (5, 6, 7, 8)], 3: [(9, 10, 11, 12)]}
    write_heads(
        path, head_rows("cam", "other.mkv", 9) + head_rows("cam", "a.mkv", 5, boxes)[::-1]
    )

    heads = load_segment_heads(path, "cam", "a.mkv")

    assert [len(frame) for frame in heads.per_frame] == [0, 2, 0, 1, 0]
    assert heads.per_frame[3].tolist() == [[9, 10, 11, 12]]
    assert (heads.width, heads.height) == (WIDTH, HEIGHT)


def test_the_same_file_name_on_another_camera_does_not_count(path):
    write_heads(path, head_rows("cam", "a.mkv", 3))

    with pytest.raises(HeadBoxesError):
        load_segment_heads(path, "other", "a.mkv")
    assert recorded_segments(path) == {("cam", "a.mkv")}


@pytest.mark.parametrize("missing", [0, 2])
def test_a_gap_in_the_frames_is_rejected(path, missing):
    rows = [row for row in head_rows("cam", "a.mkv", 5) if row[2] != missing]
    write_heads(path, rows)

    with pytest.raises(HeadBoxesError):
        load_segment_heads(path, "cam", "a.mkv")


def test_a_box_with_missing_coordinates_is_rejected(path):
    """少一個座標不能當成「這一格沒有頭」。"""
    write_heads(path, head_rows("cam", "a.mkv", 2, {1: [(40, None, 80, 70)]}))

    with pytest.raises(HeadBoxesError):
        load_segment_heads(path, "cam", "a.mkv")


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), 1e20])
def test_a_box_far_off_the_picture_is_rejected(path, bad):
    """這種座標換成整數會溢位，那顆頭不會被遮到，也沒有任何錯誤。"""
    write_heads(path, head_rows("cam", "a.mkv", 2, {1: [(10, 10, bad, 50)]}))

    with pytest.raises(HeadBoxesError):
        load_segment_heads(path, "cam", "a.mkv")


def test_mixed_frame_sizes_are_rejected(path):
    rows = head_rows("cam", "a.mkv", 2)
    write_heads(path, [rows[0], (*rows[1][:-2], 3840, 2160)])

    with pytest.raises(HeadBoxesError):
        load_segment_heads(path, "cam", "a.mkv")


def test_missing_file_and_missing_columns_are_reported(path):
    with pytest.raises(HeadBoxesMissingError):
        require_columns(path)

    pl.DataFrame({"camera_id": ["cam"]}).write_parquet(path)
    with pytest.raises(HeadBoxesError):
        require_columns(path)

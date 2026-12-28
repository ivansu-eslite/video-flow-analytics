"""人頭框檔的契約：每一格都有紀錄、框是原始解析度、對得回是哪一支影片。

這份檔只有遮蔽影片在用，寫錯的症狀都是「遮錯位置」或「整支沒遮」，而檔案本身看起來
完全正常。所以這裡釘的是遮蔽端賴以判斷的幾件事，不是欄位好不好看。
"""

import datetime
import queue
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

from video_analyze.config.constants import (
    FBODY_CLASS_ID,
    HEAD_BOXES_SCHEMA,
    HEAD_CLASS_ID,
)
from video_analyze.services import head_boxes as hb
from video_analyze.services import tracking_results as tr
from video_analyze.services.head_boxes import HeadBoxCollector, heads_in_source_pixels
from video_analyze.services.letterbox import letterbox_params
from video_analyze.services.pipeline import segment_names_by_start
from video_analyze.services.track_worker import (
    TRACK_DONE,
    TRACK_FAILED,
    run_track_worker,
    to_payload,
)
from video_analyze.services.tracking_results import tmp_path_for
from video_analyze.services.video_reader import FrameShape, SegmentInfo

_TAIPEI = ZoneInfo("Asia/Taipei")
_FIRST = datetime.datetime(2026, 5, 1, 9, 0, tzinfo=_TAIPEI)
_SECOND = datetime.datetime(2026, 5, 1, 9, 5, tzinfo=_TAIPEI)
_SEGMENTS = {_FIRST: "010000.000Z.mkv", _SECOND: "010500.000Z.mkv"}
_4K = FrameShape(height=2160, width=3840)

# 推論尺度（640×384，上下各填 12）；4K 的換算是 x*6、(y-12)*6
_HEAD = (30.0, 45.0, 44.0, 62.0, 0.9, HEAD_CLASS_ID)
_HEAD_IN_4K = [180.0, 198.0, 264.0, 300.0]
_BODY = (27.0, 42.0, 67.0, 145.0, 0.8, FBODY_CLASS_ID)


def _detections(*rows) -> np.ndarray:
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def _run(tmp_path: Path, frames, last_signal=TRACK_DONE, heads=True) -> tuple[Path, Path]:
    """`frames` 為 `(偵測框, frame_index, timestamp)` 的清單。"""
    part = tmp_path / "shard0.parquet"
    head_part = tmp_path / "heads0.parquet"
    track_queue: queue.Queue = queue.Queue()
    for boxes, frame_index, timestamp in frames:
        track_queue.put(to_payload(0, boxes.copy(), frame_index, timestamp))
    track_queue.put(last_signal)
    run_track_worker(
        track_queue=track_queue,
        stream_names=["loc_cam001"],
        frame_shapes=[_4K],
        part_path=part,
        shard_id=0,
        owned_stream_ids=frozenset({0}),
        segment_names=[_SEGMENTS] if heads else None,
        head_part_path=head_part if heads else None,
    )
    return part, head_part


def _at(start: datetime.datetime, index: int) -> datetime.datetime:
    return start + datetime.timedelta(seconds=index / 20)


def test_every_frame_is_recorded_even_without_heads(tmp_path):
    """沒有頭的格（有人沒頭、整格沒偵測）各留一列 null，格數才數得出來。"""
    _part, head_part = _run(
        tmp_path,
        [
            (_detections(_HEAD, _BODY), 0, _at(_FIRST, 0)),
            (_detections(_BODY), 1, _at(_FIRST, 1)),
            (_detections(), 2, _at(_FIRST, 2)),
            (_detections(_HEAD, _HEAD), 3, _at(_FIRST, 3)),
        ],
    )

    df = pl.read_parquet(head_part)
    assert df["frame_id"].to_list() == [0, 1, 2, 3, 3]
    assert df["x1"].is_null().to_list() == [False, True, True, False, False]
    assert df.filter(pl.col("x1").is_null()).select("y1", "x2", "y2", "conf").null_count().row(
        0
    ) == (2, 2, 2, 2)
    assert df.schema == pl.Schema(HEAD_BOXES_SCHEMA)


def test_boxes_are_in_source_pixels(tmp_path):
    _part, head_part = _run(tmp_path, [(_detections(_HEAD, _BODY), 0, _FIRST)])

    row = pl.read_parquet(head_part).row(0, named=True)
    assert [row[c] for c in ("x1", "y1", "x2", "y2")] == pytest.approx(_HEAD_IN_4K, abs=0.01)
    assert row["conf"] == pytest.approx(0.9)
    assert (row["frame_width"], row["frame_height"]) == (3840, 2160)


def test_boxes_in_the_padding_are_clipped_to_the_picture(tmp_path):
    """推論畫面上下各有 12 px 填充帶，框伸進去的部分換算回來會變成負的座標。"""
    overflowing = (30.0, 5.0, 44.0, 40.0, 0.9, HEAD_CLASS_ID)
    _part, head_part = _run(tmp_path, [(_detections(overflowing), 0, _FIRST)])

    assert pl.read_parquet(head_part)["y1"].to_list() == [0.0]


def test_frames_are_filed_under_their_own_segment(tmp_path):
    """frame_id 跨片段會重複，換片段時檔名要跟著換，否則框會遮到別支影片上。"""
    _part, head_part = _run(
        tmp_path,
        [
            (_detections(_HEAD), 0, _at(_FIRST, 0)),
            (_detections(), 1, _at(_FIRST, 1)),
            (_detections(_HEAD), 0, _at(_SECOND, 0)),
            (_detections(), 1, _at(_SECOND, 1)),
        ],
    )

    assert pl.read_parquet(head_part).select("segment", "frame_id").rows() == [
        ("010000.000Z.mkv", 0),
        ("010000.000Z.mkv", 1),
        ("010500.000Z.mkv", 0),
        ("010500.000Z.mkv", 1),
    ]


def test_an_unknown_segment_start_is_rejected(tmp_path):
    stranger = _FIRST + datetime.timedelta(minutes=1)
    with pytest.raises(RuntimeError, match="對不到當天任何片段"):
        _run(tmp_path, [(_detections(_HEAD), 0, stranger)])

    assert not (tmp_path / "heads0.parquet").exists()


def test_tracking_results_do_not_depend_on_saving_heads(tmp_path):
    """多存人頭框不能改到追蹤結果的任何一個值。"""
    frames = [(_detections(_HEAD, _BODY), i, _at(_FIRST, i)) for i in range(5)]
    (tmp_path / "with").mkdir()
    (tmp_path / "without").mkdir()

    with_heads, _ = _run(tmp_path / "with", frames)
    without_heads, head_part = _run(tmp_path / "without", frames, heads=False)

    assert pl.read_parquet(with_heads).height > 0
    assert pl.read_parquet(with_heads).equals(pl.read_parquet(without_heads))
    assert not head_part.exists()


def test_a_failure_discards_both_tmp_files(tmp_path, monkeypatch):
    """上游中途失敗時兩份半成品都要清掉。門檻降到 1 讓暫存檔真的被建出來。"""
    monkeypatch.setattr(hb, "_FLUSH_EVERY_ROWS", 1)
    monkeypatch.setattr(tr, "_FLUSH_EVERY_ROWS", 1)
    created: list[Path] = []
    real_flush = HeadBoxCollector._flush

    def _recording_flush(self):
        real_flush(self)
        created.append(self._tmp_path)

    monkeypatch.setattr(HeadBoxCollector, "_flush", _recording_flush)

    with pytest.raises(RuntimeError, match="推論進程中途例外"):
        _run(tmp_path, [(_detections(_HEAD, _BODY), 0, _FIRST)], last_signal=TRACK_FAILED)

    assert created == [tmp_path_for(tmp_path / "heads0.parquet")]
    assert list(tmp_path.iterdir()) == []


def test_segment_names_are_required_to_save_heads(tmp_path):
    with pytest.raises(ValueError, match="segment_names"):
        run_track_worker(
            track_queue=queue.Queue(),
            stream_names=["loc_cam001"],
            frame_shapes=[_4K],
            part_path=tmp_path / "shard0.parquet",
            shard_id=0,
            owned_stream_ids=frozenset({0}),
            head_part_path=tmp_path / "heads0.parquet",
        )


def test_segment_lookup_uses_the_file_name():
    segments = [SegmentInfo(path=Path("/bucket/cam") / n, start=s) for s, n in _SEGMENTS.items()]

    assert segment_names_by_start([segments]) == [_SEGMENTS]


def test_extracting_heads_leaves_the_detections_untouched():
    boxes = _detections(_HEAD, _BODY)
    before = boxes.copy()

    heads = heads_in_source_pixels(boxes, letterbox_params(2160, 3840))

    assert heads.shape == (1, 5)
    assert np.array_equal(boxes, before)
    assert heads_in_source_pixels(None, letterbox_params(2160, 3840)).shape == (0, 5)


def test_rows_survive_several_flushes(tmp_path, monkeypatch):
    monkeypatch.setattr(hb, "_FLUSH_EVERY_ROWS", 3)
    collector = HeadBoxCollector(tmp_path / "heads0.parquet")
    for i in range(10):
        collector.add("cam", "a.mkv", i, np.full((i % 3, 5), i, np.float32), 1920, 1080)
    collector.save()

    df = pl.read_parquet(tmp_path / "heads0.parquet")
    assert df["frame_id"].unique().sort().to_list() == list(range(10))
    assert df.filter(pl.col("x1").is_not_null()).select(pl.col("x1") == pl.col("frame_id"))[
        "x1"
    ].all()


def test_a_shard_without_frames_still_writes_the_schema(tmp_path):
    HeadBoxCollector(tmp_path / "heads0.parquet").save()

    df = pl.read_parquet(tmp_path / "heads0.parquet")
    assert df.height == 0
    assert df.schema == pl.Schema(HEAD_BOXES_SCHEMA)

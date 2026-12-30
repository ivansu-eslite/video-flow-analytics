"""合成影片與人頭框檔，讓整條流程不必用到真的錄影或顯示卡。"""

import datetime
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import polars as pl
import pytest

WIDTH, HEIGHT = 128, 96
DAY = datetime.date(2026, 8, 1)
# 攝影機的時間戳不是等間隔的，輸出要逐格照抄
PTS_STEPS = (0, 33, 133, 167, 233)


def pts_of(index: int) -> int:
    return index // len(PTS_STEPS) * 300 + PTS_STEPS[index % len(PTS_STEPS)]


def write_video(
    path: Path, frames: int, seed: int = 0, size=(WIDTH, HEIGHT), pixel_format="yuv420p"
) -> None:
    """一支 H.265 小影片，每格是不同的雜訊。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    width, height = size
    with av.open(str(path), "w", format="matroska") as container:
        stream = container.add_stream("libx265", rate=15)
        stream.width, stream.height, stream.pix_fmt = width, height, pixel_format
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        stream.codec_context.max_b_frames = 0
        # frame-threads=1：預設的多格並行在這麼小的畫面上會偶發卡死
        stream.options = {
            "preset": "ultrafast",
            "x265-params": "log-level=error:frame-threads=1",
        }
        for index in range(frames):
            image = rng.integers(16, 235, (height * 3 // 2, width), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="yuv420p")
            frame = frame.reformat(format=pixel_format)
            frame.pts, frame.time_base = pts_of(index), Fraction(1, 1000)
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))


def head_rows(
    camera: str,
    segment: str,
    frames: int,
    boxes: dict[int, list[tuple]] | None = None,
    size=(WIDTH, HEIGHT),
) -> list[tuple]:
    """`boxes` 是「第幾格 → 人頭框清單」；沒列到的格留一列 null。"""
    rows = []
    for index in range(frames):
        for box in (boxes or {}).get(index) or [(None,) * 4]:
            rows.append((camera, segment, index, *box, 0.9, *size))
    return rows


def write_heads(path: Path, rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        rows,
        schema={
            "camera_id": pl.Utf8,
            "segment": pl.Utf8,
            "frame_id": pl.Int64,
            "x1": pl.Float32,
            "y1": pl.Float32,
            "x2": pl.Float32,
            "y2": pl.Float32,
            "conf": pl.Float32,
            "frame_width": pl.Int64,
            "frame_height": pl.Int64,
        },
        orient="row",
    ).write_parquet(path)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """有兩路攝影機登錄的 bucket；cwd 切到暫存目錄，`outputs/` 才不會寫進 repo。"""
    monkeypatch.chdir(tmp_path)
    bucket = tmp_path / "bucket_test"
    bucket.mkdir()
    (bucket / "camera_registry.yaml").write_text(
        """
bucket_name: bucket_test
storage:
  file_ext: mkv
cameras:
  - {location: loc, camera_id: cam001, ip: 10.0.0.1}
  - {location: loc, camera_id: cam002, ip: 10.0.0.2}
""",
        encoding="utf-8",
    )
    return tmp_path


def source_path(root: Path, camera: str, segment: str) -> Path:
    return root / "bucket_test" / camera / f"{DAY:%Y/%m/%d}" / segment


def day_dir(root: Path) -> Path:
    return root / "outputs" / "bucket_test" / DAY.isoformat()

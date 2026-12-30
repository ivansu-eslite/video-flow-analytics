"""讀 `head_boxes.parquet`，並擋下資料不齊的影片。"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl

from head_masking.config.constants import HEAD_BOXES_COLUMNS


class HeadBoxesError(ValueError):
    """人頭框不齊，或跟影片對不上：不知道某些格的頭在哪裡，不能照做。"""


class HeadBoxesMissingError(FileNotFoundError):
    """當天還沒有人頭框檔，要先重跑偵測。

    自成一型：polars 讀不到檔也丟 `FileNotFoundError`，但沒有說該怎麼辦。
    """


class SegmentHeads(NamedTuple):
    """一支影片的人頭框。

    Attributes:
        per_frame: 每一格的人頭框 `[M, 4]`，索引即格數；沒有人頭的格是空陣列。
        width: 偵測時的畫面寬。
        height: 偵測時的畫面高。
    """

    per_frame: list[np.ndarray]
    width: int
    height: int


def require_columns(path: Path) -> None:
    """檔案不存在或缺欄就報錯，在開工前擋下。

    Raises:
        HeadBoxesMissingError: 沒有人頭框檔。
        HeadBoxesError: 缺少需要的欄位。
    """
    if not path.exists():
        raise HeadBoxesMissingError(
            f"找不到 {path}。遮蔽要用偵測時存下的人頭框，請先對同一天重跑 video_analyze"
            "（在它開始存人頭框之前分析過的日期也要重跑）。"
        )
    missing = set(HEAD_BOXES_COLUMNS) - set(pl.read_parquet_schema(path))
    if missing:
        raise HeadBoxesError(f"{path} 缺少欄位 {sorted(missing)}，請用現在的 video_analyze 重跑。")


def recorded_segments(path: Path) -> set[tuple[str, str]]:
    """人頭框檔裡有哪些 `(攝影機, 片段檔名)`。"""
    return set(pl.scan_parquet(path).select("camera_id", "segment").unique().collect().rows())


def load_segment_heads(path: Path, camera_id: str, segment: str) -> SegmentHeads:
    """只讀一支影片的人頭框，並確認每一格都有紀錄。

    Raises:
        HeadBoxesError: 沒有這支影片、格數不連續、尺寸不只一種、有人頭框只記了部分座標，
            或座標離畫面太遠。這幾種都代表不知道某些格的人頭在哪裡，不能當成「沒有人頭」照做。
    """
    rows = (
        pl.scan_parquet(path)
        .filter((pl.col("camera_id") == camera_id) & (pl.col("segment") == segment))
        .select(HEAD_BOXES_COLUMNS)
        .sort("frame_id", maintain_order=True)
        .collect()
    )
    if rows.is_empty():
        raise HeadBoxesError(f"人頭框裡沒有 {camera_id}/{segment} 這支影片，請先對它跑偵測。")
    frame_ids = rows["frame_id"].to_numpy()
    present, starts = np.unique(frame_ids, return_index=True)
    if present[0] != 0 or present[-1] != len(present) - 1:
        raise HeadBoxesError(
            f"{camera_id}/{segment} 的人頭框格數不連續：最後一格是 {present[-1]}，"
            f"卻只有 {len(present)} 格有紀錄。"
        )
    sizes = rows.select("frame_width", "frame_height").unique().rows()
    if len(sizes) != 1:
        raise HeadBoxesError(f"{camera_id}/{segment} 的人頭框有不只一種畫面尺寸：{sizes}。")
    boxes = rows.select("x1", "y1", "x2", "y2").cast(pl.Float32).to_numpy()
    absent = np.isnan(boxes)
    if (absent.any(axis=1) != absent.all(axis=1)).any():
        raise HeadBoxesError(f"{camera_id}/{segment} 有人頭框只記了部分座標，不知道頭在哪裡。")
    # 偵測存的框都在畫面內，留一倍的餘裕；無限大或離譜的數字會讓後面的計算溢位，那顆頭就沒遮到
    if (np.abs(boxes) > 2 * max(sizes[0])).any():
        raise HeadBoxesError(f"{camera_id}/{segment} 有人頭框的座標離畫面太遠，檔案可能壞了。")
    per_frame = [
        # null 讀成 NaN，是「這一格沒有人頭」的那一列
        frame[~np.isnan(frame).any(axis=1)]
        for frame in np.split(boxes, starts[1:])
    ]
    return SegmentHeads(per_frame, *sizes[0])

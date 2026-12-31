"""把每一格的人頭偵測框存成 `head_boxes.parquet`，供遮蔽影片時使用。

`tracking_results.parquet` 一列是一個人，把人頭加進去會讓下游的人數算錯，所以另存
一份（見 ADR-019）。存的是偵測當下的原始框（已裁進畫面、換算回原始解析度），不做
任何放大或補格。

**沒有人頭的格也要留一列**（座標與信心為 null）：遮蔽端靠它分辨「這一格沒有頭」與
「這一格沒有分析到」。後者若被當成前者，產出的就是一支完全沒遮的影片。
"""

from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from vfa_observability import StructuredLogger

from video_analyze.config.constants import HEAD_BOXES_SCHEMA, HEAD_CLASS_ID
from video_analyze.services.letterbox import unscale_boxes_inplace
from video_analyze.services.tracking_results import identity_of, tmp_path_for

logger = StructuredLogger(component="head_boxes")

# 累積這麼多列就寫一個 row group，與追蹤結果同一個量級
_FLUSH_EVERY_ROWS = 200_000

# x1、y1、x2、y2、conf
_HEAD_COLUMNS = 5
_NO_HEAD_ROW = np.full((1, _HEAD_COLUMNS), np.nan, dtype=np.float32)


def heads_in_source_pixels(
    box_data: np.ndarray | None, unscale: tuple[float, int, int]
) -> np.ndarray:
    """從一格的偵測框取出人頭，座標換算回原始解析度。

    回傳的是複本，不動傳進來的陣列。

    Args:
        box_data: 單格的 N×6 偵測陣列（x1、y1、x2、y2、conf、cls），推論尺度、已裁進
            內容區；該格沒有任何偵測時為 `None`。
        unscale: 該路的 `(scale, pad_x, pad_y)`（`letterbox.letterbox_params`）。

    Returns:
        `[M, 5]` 的陣列（x1、y1、x2、y2、conf）；沒有人頭時 M 為 0。
    """
    if box_data is None:
        return np.zeros((0, _HEAD_COLUMNS), dtype=np.float32)
    # 布林索引取出來的就是複本
    heads = box_data[box_data[:, 5] == HEAD_CLASS_ID, :_HEAD_COLUMNS]
    unscale_boxes_inplace(heads, *unscale)
    return heads


class HeadBoxCollector:
    """收集每格的人頭框，滿一定列數就寫一個 row group。

    暫存檔、改名與丟棄的規則同 `TrackingResultCollector`：先寫 `.tmp`，`save()` 才改成
    正式檔名，中途例外由呼叫端呼叫 `discard()`。

    每格只存整塊陣列、寫檔時才一次接起來：追蹤進程是下一個候選瓶頸，逐列 append 會
    吃掉它的餘裕。
    """

    def __init__(self, results_path: Path):
        self._results_path = results_path
        self._tmp_path = tmp_path_for(results_path)
        self._tmp_identity: tuple[int, int] | None = None
        self._writer: pq.ParquetWriter | None = None
        self._total_rows = 0
        self._reset_buffer()

    def _reset_buffer(self) -> None:
        self._frames: list[tuple[str, str, int, int, int]] = []
        self._boxes: list[np.ndarray] = []
        self._pending_rows = 0

    def add(
        self,
        camera_id: str,
        segment: str,
        frame_index: int,
        heads: np.ndarray,
        frame_width: int,
        frame_height: int,
    ) -> None:
        """加入一格的人頭框；沒有人頭時留一列 null。

        Args:
            camera_id: 該路的 `stream_dirname`。
            segment: 該格所屬片段的檔名。`frame_index` 跨片段會重複，少了它對不回影片。
            frame_index: 該格在片段內的序號（從 0 起算）。
            heads: `heads_in_source_pixels` 的輸出。
            frame_width: 該路的原始影像寬度。
            frame_height: 該路的原始影像高度。
        """
        boxes = heads if len(heads) else _NO_HEAD_ROW
        self._frames.append((camera_id, segment, frame_index, frame_width, frame_height))
        self._boxes.append(boxes)
        self._pending_rows += len(boxes)
        if self._pending_rows >= _FLUSH_EVERY_ROWS:
            self._flush()

    def _pending_table(self):
        frames = pl.DataFrame(
            self._frames,
            schema={
                name: HEAD_BOXES_SCHEMA[name]
                for name in ("camera_id", "segment", "frame_id", "frame_width", "frame_height")
            },
            orient="row",
        )
        rows_per_frame = [len(boxes) for boxes in self._boxes]
        boxes = np.concatenate([np.zeros((0, _HEAD_COLUMNS), np.float32), *self._boxes])
        return (
            frames[np.repeat(np.arange(len(frames)), rows_per_frame)]
            .with_columns(
                pl.Series(name, boxes[:, i], dtype=pl.Float32).fill_nan(None)
                for i, name in enumerate(("x1", "y1", "x2", "y2", "conf"))
            )
            .select(list(HEAD_BOXES_SCHEMA))
            .to_arrow()
        )

    def _flush(self) -> None:
        table = self._pending_table()
        if self._writer is None:
            self._tmp_path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = pq.ParquetWriter(str(self._tmp_path), table.schema)
            self._tmp_identity = identity_of(self._tmp_path)
        self._writer.write_table(table)
        self._total_rows += self._pending_rows
        self._reset_buffer()

    def save(self) -> None:
        """寫完剩下的資料，把暫存檔改成正式檔名；整天沒有影格時寫出零列的檔。

        Raises:
            RuntimeError: 暫存檔已經不是自己建的那一份。
        """
        if self._pending_rows or self._writer is None:
            self._flush()
        self._writer.close()
        if identity_of(self._tmp_path) != self._tmp_identity:
            raise RuntimeError(
                f"暫存檔 {self._tmp_path} 已不是本次執行建立的那一份（被刪掉或換成別的"
                "檔），不能改名成正式檔名。請確認沒有其他程序在寫這個輸出目錄後重跑。"
            )
        self._tmp_path.replace(self._results_path)
        self._tmp_identity = None
        logger.info("人頭框已寫入", path=str(self._results_path), rows=self._total_rows)

    def discard(self) -> None:
        """中途例外時呼叫：關檔並刪掉自己建的暫存檔。"""
        try:
            if self._writer is not None:
                self._writer.close()
        finally:
            if (
                self._tmp_identity is not None
                and identity_of(self._tmp_path) == self._tmp_identity
            ):
                self._tmp_path.unlink()

"""決定每一格要遮哪些位置，並在顯示卡上畫橢圓形馬賽克。

直接改解碼出來的那一張 YUV 畫面，不搬回主記憶體、也不轉成 RGB，橢圓以外的像素因此逐值
不變。畫的程式在同資料夾的 `mosaic.cu`，由 CuPy 編譯與呼叫。
"""

from pathlib import Path
from typing import NamedTuple

import cupy as cp
import numpy as np
from av.video.frame import VideoFrame
from av.video.plane import VideoPlane

from head_masking.config.constants import (
    BOX_SCALE,
    GRAY,
    HISTORY_FRAMES,
    MAX_GRAY_SIDE,
    MOSAIC_GRID,
)

_SOURCE = Path(__file__).with_name("mosaic.cu")
_THREADS_PER_BLOCK = 256


def expand_boxes(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """偵測框以中心放大，再往外對齊到偶數（色度是 2×2 取樣，奇數對不齊）。

    不裁進畫面：先裁再取內切橢圓的話，貼著畫面邊緣的頭，橢圓中心會往內偏，靠邊那側
    反而露出來。超出畫面的部分畫的時候才略過。

    Args:
        boxes: `[M, 4]` 的 `(x1, y1, x2, y2)`，原始解析度的像素。
        width: 畫面寬（偶數）。
        height: 畫面高（偶數）。

    Returns:
        `[K, 4]` 的整數矩形，順序不變；沒有任何部分在畫面內的已去掉。
    """
    x1, y1, x2, y2 = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).T
    grow_x = (x2 - x1) * (BOX_SCALE - 1) / 2
    grow_y = (y2 - y1) * (BOX_SCALE - 1) / 2
    left, top = (np.floor(v / 2) * 2 for v in (x1 - grow_x, y1 - grow_y))
    right, bottom = (np.ceil(v / 2) * 2 for v in (x2 + grow_x, y2 + grow_y))
    seen = (np.minimum(right, width) > np.maximum(left, 0)) & (
        np.minimum(bottom, height) > np.maximum(top, 0)
    )
    return np.stack([left, top, right, bottom], axis=1)[seen].astype(np.int64)


def plan_rects(per_frame: list[np.ndarray], width: int, height: int) -> list[np.ndarray]:
    """一支影片每一格要遮哪些矩形：當格加前 `HISTORY_FRAMES` 格的框，由舊到新。

    一支影片算一次，開頭幾格不會帶到前一支的框：相鄰兩支之間可能有空檔，前一支的位置
    不可靠。

    Args:
        per_frame: 每一格的原始人頭框 `[M, 4]`。
        width: 畫面寬。
        height: 畫面高。
    """
    own = [expand_boxes(boxes, width, height) for boxes in per_frame]
    return [np.concatenate(own[max(0, i - HISTORY_FRAMES) : i + 1]) for i in range(len(own))]


class BoxTable(NamedTuple):
    """一支影片的全部矩形，排成 `mosaic.cu` 讀的格式。

    Attributes:
        boxes: 每列一個矩形，欄位照 `mosaic.cu` 的 `struct Box`。
        start: 第 i 格的矩形是 `boxes[start[i]:start[i + 1]]`。
        rows: 每一格的矩形在畫面內共佔幾列（亮度，重疊的重複算）。
        pixels: 同上，共佔幾個像素。
    """

    boxes: np.ndarray
    start: np.ndarray
    rows: np.ndarray
    pixels: np.ndarray


def box_table(rects: list[np.ndarray], width: int, height: int) -> BoxTable:
    """把 `plan_rects` 的結果排成一張表，整張一次傳上顯示卡。"""
    start = np.concatenate([[0], np.cumsum([len(r) for r in rects])])
    every = np.concatenate(rects)
    seen_width = np.minimum(every[:, 2], width) - np.maximum(every[:, 0], 0)
    seen_height = np.minimum(every[:, 3], height) - np.maximum(every[:, 1], 0)
    gray = np.minimum(seen_width, seen_height) <= MAX_GRAY_SIDE
    rows = np.concatenate([[0], np.cumsum(seen_height)])
    pixels = np.concatenate([[0], np.cumsum(seen_width * seen_height)])
    first = np.repeat(start[:-1], np.diff(start))  # 每個矩形所在那一格的第一個
    boxes = np.column_stack(
        [every, gray, rows[:-1] - rows[first], pixels[:-1] - pixels[first]]
    ).astype(np.int32)
    return BoxTable(boxes, start, np.diff(rows[start]), np.diff(pixels[start]))


class _Plane:
    """讓 CuPy 接得了 PyAV 的平面：CuPy 會多傳幾個 PyAV 18.1 不認得的參數，這裡丟掉。"""

    def __init__(self, plane: VideoPlane):
        self._plane = plane

    def __dlpack__(self, **_ignored):
        return self._plane.__dlpack__()

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._plane.__dlpack_device__()


class Mosaic:
    """把一支影片的每一格就地打上馬賽克。

    要在 FFmpeg 開了顯示卡（`SourceVideo`）之後才建立：FFmpeg 要求的顯示卡設定跟 CuPy 預設的
    不同，CuPy 先開的話，FFmpeg 會開不起來。
    """

    def __init__(self, rects: list[np.ndarray], width: int, height: int):
        """
        Args:
            rects: `plan_rects` 的結果。
            width: 畫面寬。
            height: 畫面高。
        """
        self._width, self._height = width, height
        self._table = box_table(rects, width, height)
        module = cp.RawModule(
            code=_SOURCE.read_text(encoding="utf-8"),
            # fmad=false：不准把乘和加併成一步算，橢圓邊界的捨入才跟一般的 float64 相同
            options=("-fmad=false", f"-DGRID={MOSAIC_GRID}", f"-DGRAY={GRAY}"),
        )
        self._cell_sums = module.get_function("cell_sums")
        self._draw = module.get_function("draw")
        self._boxes = cp.asarray(self._table.boxes)
        most = int(np.diff(self._table.start).max())
        self._sums = cp.zeros((most, 3, MOSAIC_GRID, MOSAIC_GRID), cp.uint32)

    def apply(self, index: int, frame: VideoFrame) -> None:
        """就地遮好第 `index` 格；回來時已經畫完。"""
        if self._table.start[index] < self._table.start[index + 1]:
            self.apply_planes(index, *(cp.from_dlpack(_Plane(p)) for p in frame.planes))

    def apply_planes(self, index: int, luma: cp.ndarray, chroma: cp.ndarray) -> None:
        """同 `apply`，吃 nv12 的兩個平面：亮度 `(h, w)`、色度 `(h/2, w/2, 2)`。

        Raises:
            ValueError: 平面的大小或型別不是這樣。照畫會寫到別的地方，頭就沒遮到。
        """
        width, height = self._width, self._height
        shapes = (luma.shape, chroma.shape)
        if shapes != ((height, width), (height // 2, width // 2, 2)) or not (
            luma.dtype == chroma.dtype == np.uint8
        ):
            raise ValueError(f"第 {index} 格的畫面格式不對：{shapes}、{luma.dtype}。")
        first, end = (int(v) for v in self._table.start[index : index + 2])
        rows, pixels = int(self._table.rows[index]), int(self._table.pixels[index])
        picture = (
            luma,
            np.int32(luma.strides[0]),
            chroma,
            np.int32(chroma.strides[0]),
            np.int32(width),
            np.int32(height),
            self._boxes[first:end],
            np.int32(end - first),
        )
        # FFmpeg 解碼與壓縮用的是預設的 stream，指定同一個才會排在解碼之後
        with cp.cuda.Stream.null as stream:
            self._sums.fill(0)
            # 色度的列數是亮度的一半、像素數是四分之一
            self._launch(self._cell_sums, picture, rows, (rows + rows // 2) * MOSAIC_GRID)
            self._launch(self._draw, picture, pixels, pixels + pixels // 4)
            # 等畫完才交給壓縮：沒有文件保證壓縮器會等，早一步讀走就是沒遮的畫面
            stream.synchronize()

    def _launch(self, function, picture: tuple, luma_items: int, total: int) -> None:
        blocks = -(-total // _THREADS_PER_BLOCK)
        function(
            (blocks * _THREADS_PER_BLOCK,),
            (_THREADS_PER_BLOCK,),
            (*picture, np.int32(luma_items), self._sums, np.int32(total)),
        )

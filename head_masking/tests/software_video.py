"""CI 沒有顯示卡時的替身：正式的讀寫影片與流程照跑，只把顯示卡的三件事換成 CPU 做。

換掉的是：解碼（改用軟體解碼）、編碼器（改用 libx265）、畫馬賽克的程式（改用下面的
`paint`）。取時間戳、容器、格數核對、換檔偵測、中止這些都是正式程式。

`paint` 同時是 `test_gpu.py` 的標準答案：照遮法的定義直接算，不看 `mosaic.cu` 怎麼寫。
"""

import av
import numpy as np

from head_masking.services import mask_segment, video_io

GRID, GRAY, MAX_GRAY_SIDE = 6, 128, 6


def ellipse(rect, width: int, height: int) -> np.ndarray:
    """像素中心落在 `rect` 內切橢圓裡（含邊上）的位置。"""
    x1, y1, x2, y2 = (int(v) for v in rect)
    x = (np.arange(width) - x1 + 0.5) / (x2 - x1) * 2 - 1
    y = (np.arange(height) - y1 + 0.5) / (y2 - y1) * 2 - 1
    return x[None, :] ** 2 + y[:, None] ** 2 <= 1


def paint(planes: list[np.ndarray], rects: np.ndarray) -> None:
    """就地遮好 Y、U、V 三個平面；色塊取原圖的平均，重疊處由後面的矩形決定。"""
    height, width = planes[0].shape
    for plane, shrink in zip(planes, (1, 2, 2), strict=True):
        original = plane.astype(np.int64)
        for x1, y1, x2, y2 in np.asarray(rects).tolist():
            left, right = max(x1, 0) // shrink, min(x2, width) // shrink
            top, bottom = max(y1, 0) // shrink, min(y2, height) // shrink
            w, h = right - left, bottom - top
            patch = np.full((h, w), GRAY)
            if min(w, h) * shrink > MAX_GRAY_SIDE:
                rows = np.arange(h) * min(GRID, h) // h
                columns = np.arange(w) * min(GRID, w) // w
                for i in np.unique(rows):
                    for j in np.unique(columns):
                        cell = np.ix_(rows == i, columns == j)
                        values = original[top:bottom, left:right][cell]
                        patch[cell] = (2 * values.sum() + values.size) // (2 * values.size)
            inside = ellipse([v // shrink for v in (x1, y1, x2, y2)], *plane.shape[::-1])
            inside = inside[top:bottom, left:right]
            plane[top:bottom, left:right][inside] = patch[inside]


def planes_of(frame: av.VideoFrame) -> list[np.ndarray]:
    """yuv420p 影格的 Y、U、V，寫進去就是改那一格。"""
    return [
        np.frombuffer(p, np.uint8).reshape(p.height, p.line_size)[:, : p.width]
        for p in frame.planes
    ]


class _Source(video_io.SourceVideo):
    def frames(self):
        for frame in super().frames():
            # 軟體解碼交出來的就是參考影格，不複製的話改了會弄髒後面幾格
            copy = av.VideoFrame.from_ndarray(frame.to_ndarray(), format=frame.format.name)
            copy.pts, copy.time_base = frame.pts, frame.time_base
            yield copy


class _Mosaic:
    def __init__(self, rects, width, height):
        self._rects = rects

    def apply(self, index, frame):
        paint(planes_of(frame), self._rects[index])


def use_software(replace=setattr) -> None:
    """`replace` 傳 `monkeypatch.setattr` 就會在測試結束時還原；子進程裡不必還原。"""
    replace(video_io, "_HWACCEL", None)
    replace(video_io, "_DECODED_FORMAT", ("yuv420p", None))
    replace(video_io, "_ENCODER", "libx265")
    replace(video_io, "_ENCODER_FORMAT", "yuv420p")
    # frame-threads=1：預設的多格並行在這麼小的畫面上會偶發卡死
    options = {"preset": "ultrafast", "x265-params": "log-level=error:frame-threads=1"}
    replace(video_io, "_ENCODER_OPTIONS", options)
    replace(mask_segment, "SourceVideo", _Source)
    replace(mask_segment, "Mosaic", _Mosaic)

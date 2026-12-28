"""在亮度與色度平面上畫橢圓形馬賽克。

直接改解碼出來的 YUV 平面，不轉成 BGR 再轉回來：省兩次整張畫面的色彩轉換，橢圓以外的
像素也因此逐值不變。
"""

from collections.abc import Iterable
from functools import lru_cache
from math import ceil, floor
from typing import NamedTuple

import cv2
import numpy as np

from head_masking.config.constants import BOX_SCALE, GRAY, MAX_GRAY_SIDE, MOSAIC_GRID


class Rect(NamedTuple):
    """矩形，可以超出畫面；四個值都是偶數（色度是 2×2 取樣，奇數對不齊）。"""

    x1: int
    y1: int
    x2: int
    y2: int


class Planes(NamedTuple):
    """一格畫面的亮度與色度，都是原陣列的 view，改它就是改那格畫面。

    `chroma` 是 nv12 的一塊 `(h/2, w/2, 2)`，或 yuv420p 的 U、V 兩塊 `(h/2, w/2)`。
    """

    luma: np.ndarray
    chroma: tuple[np.ndarray, ...]


def split_planes(frame: np.ndarray, pixel_format: str) -> Planes:
    """把 `av` 的 `to_ndarray()` 輸出 `(h*3/2, w)` 拆成平面。

    Raises:
        ValueError: 不是 nv12 或 yuv420p。兩者的陣列形狀相同、排法不同，猜錯不會報錯，
            只會畫出顏色錯亂的馬賽克。
    """
    height, width = frame.shape[0] * 2 // 3, frame.shape[1]
    luma, chroma = frame[:height], frame[height:]
    if pixel_format == "nv12":
        return Planes(luma, (chroma.reshape(height // 2, width // 2, 2),))
    if pixel_format == "yuv420p":
        u, v = chroma.reshape(2, height // 2, width // 2)
        return Planes(luma, (u, v))
    raise ValueError(f"不支援的像素格式 {pixel_format}，只處理 nv12 與 yuv420p。")


def expand_box(box: np.ndarray, width: int, height: int) -> Rect | None:
    """偵測框以中心放大，再往外對齊到偶數。

    不裁進畫面：先裁再取內切橢圓的話，貼著畫面邊緣的頭，橢圓中心會往內偏，靠邊那側
    反而露出來。超出畫面的部分由 `mosaic_ellipse` 略過。

    Args:
        box: `(x1, y1, x2, y2)`，原始解析度的像素。
        width: 畫面寬（偶數）。
        height: 畫面高（偶數）。

    Returns:
        要遮的矩形；沒有任何部分在畫面內時為 `None`。
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    grow_x = (x2 - x1) * (BOX_SCALE - 1) / 2
    grow_y = (y2 - y1) * (BOX_SCALE - 1) / 2
    rect = Rect(
        floor((x1 - grow_x) / 2) * 2,
        floor((y1 - grow_y) / 2) * 2,
        ceil((x2 + grow_x) / 2) * 2,
        ceil((y2 + grow_y) / 2) * 2,
    )
    seen = _visible(rect, width, height)
    if seen.x2 <= seen.x1 or seen.y2 <= seen.y1:
        return None
    return rect


def _visible(rect: Rect, width: int, height: int) -> Rect:
    return Rect(max(0, rect.x1), max(0, rect.y1), min(width, rect.x2), min(height, rect.y2))


@lru_cache(maxsize=512)
def _ellipse_mask(width: int, height: int) -> np.ndarray:
    """內切於 `width × height` 的橢圓，裡面 255、外面 0。同一個框會連畫 4 格，故快取。"""
    x = (np.arange(width) + 0.5) / width * 2 - 1
    y = (np.arange(height) + 0.5) / height * 2 - 1
    mask = (x[None, :] ** 2 + y[:, None] ** 2 <= 1).astype(np.uint8) * 255
    mask.setflags(write=False)
    return mask


def _mosaic_plane(plane: np.ndarray, rect: Rect, gray: bool) -> None:
    seen = _visible(rect, plane.shape[1], plane.shape[0])
    roi = plane[seen.y1 : seen.y2, seen.x1 : seen.x2]
    height, width = roi.shape[:2]
    if gray:
        patch = np.full_like(roi, GRAY)
    else:
        cells = (min(MOSAIC_GRID, width), min(MOSAIC_GRID, height))
        small = cv2.resize(roi, cells, interpolation=cv2.INTER_AREA)
        patch = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
    # 用遮罩複製而不是布林索引：結果相同，實測快兩倍以上
    ellipse = _ellipse_mask(rect.x2 - rect.x1, rect.y2 - rect.y1)
    left, top = seen.x1 - rect.x1, seen.y1 - rect.y1
    cv2.copyTo(patch, ellipse[top : top + height, left : left + width], roi)


def mosaic_ellipse(planes: Planes, rect: Rect) -> None:
    """把 `rect` 內切的橢圓就地打上馬賽克；框太小時填灰。"""
    seen = _visible(rect, planes.luma.shape[1], planes.luma.shape[0])
    gray = min(seen.x2 - seen.x1, seen.y2 - seen.y1) <= MAX_GRAY_SIDE
    _mosaic_plane(planes.luma, rect, gray)
    for chroma in planes.chroma:
        _mosaic_plane(chroma, Rect(*(v // 2 for v in rect)), gray)


def mask_frame(planes: Planes, history: Iterable[np.ndarray]) -> None:
    """把當格與前幾格的人頭框都遮起來。

    Args:
        planes: 要改的畫面。
        history: 各格的原始人頭框 `[M, 4]`，由舊到新，最後一個是當格。
    """
    height, width = planes.luma.shape
    for boxes in history:
        for box in boxes:
            rect = expand_box(box, width, height)
            if rect is not None:
                mosaic_ellipse(planes, rect)

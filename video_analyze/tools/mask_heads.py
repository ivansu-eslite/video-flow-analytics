#!/usr/bin/env python3
"""把影片裡的人頭遮起來，輸出一支新的影片（試用工具，用來看去識別化的效果）。

偵測用 `.pt` 權重（CrowdHuman 三類：0=head、1=vbody、2=fbody，只取 head），逐格遮住
偵測框後交給 ffmpeg 壓成 H.265。四種遮法用參數切換：

- 疊框（`--hold 3`，預設）：當格加前 3 格的框一起遮，補掉偵測偶爾漏掉的那幾格；
  不疊框（`--hold 0`）只遮當格的框。
- 色塊（`--style fill`，預設）：框內填單一灰色，什麼都不留；
  馬賽克（`--style mosaic`）：框內縮成 6×6 格再放大。
- 方形（預設）或橢圓（`--shape ellipse`）。

**輸出不含聲音**：原片有錄音時，只遮畫面不遮聲音，聲音照樣洩漏，所以一律 `-an`。

**這是試用版，沒有追蹤補漏格**，已知漏遮率約 7%（見 `video_analyze/README.md`
「人頭遮蔽工具（試用）」）。`tools/` 不隨 wheel 出貨、不在 `YOLODetector` 推論路徑上
（ADR-011）。

用法（在 repo 根目錄執行）：

    uv run --package video_analyze python video_analyze/tools/mask_heads.py \
        bucket_20260801_small/test_cam007/2026/08/01/060500.800Z.mkv \
        outputs/deid/cam007_0605.mp4 \
        --weights 20260714-153811_yolo26m_baseline.pt --start 60 --duration 60
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

FILL_COLOR = (128, 128, 128)
MOSAIC_BLOCKS = 6
STYLES = ("fill", "mosaic")
SHAPES = ("rect", "ellipse")
ENCODERS = ("hevc_nvenc", "libx265")


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"不能是負數：{value}")
    return value


def _non_negative_float(text: str) -> float:
    value = float(text)
    if not value >= 0:  # 也擋 NaN
        raise argparse.ArgumentTypeError(f"不能是負數：{text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="把影片裡的人頭遮起來")
    p.add_argument("input", type=Path, help="輸入影片")
    p.add_argument("output", type=Path, help="輸出的影片檔案路徑（不是資料夾）")
    p.add_argument("--weights", type=Path, required=True, help="head 偵測權重（.pt）")
    p.add_argument("--style", choices=STYLES, default="fill", help="色塊或馬賽克")
    p.add_argument("--shape", choices=SHAPES, default="rect", help="方形或橢圓")
    p.add_argument(
        "--hold", type=_non_negative_int, default=3, help="疊前幾格的框；0＝不疊框"
    )
    p.add_argument(
        "--grow", type=_non_negative_float, default=0.25, help="框往外擴的比例"
    )
    p.add_argument("--conf", type=float, default=0.15, help="偵測信心門檻")
    p.add_argument("--imgsz", type=int, default=1280, help="偵測時的輸入尺寸（長邊）")
    p.add_argument("--start", type=float, default=0.0, help="從第幾秒開始")
    p.add_argument("--duration", type=float, default=None, help="處理幾秒；不給就到結尾")
    p.add_argument(
        "--encoder", choices=ENCODERS, default="hevc_nvenc",
        help="hevc_nvenc 用 NVIDIA 顯示卡壓縮；沒有顯示卡改 libx265（CPU，慢很多）",
    )
    return p


def window_boxes(history: list[np.ndarray], hold: int) -> np.ndarray:
    """最近 hold+1 格（含當格）的框合在一起，shape (N, 4)，xyxy。"""
    recent = history[-(hold + 1):]
    return np.concatenate(recent) if recent else np.zeros((0, 4))


def expand_boxes(
    boxes: np.ndarray, grow: float, width: int, height: int
) -> list[tuple[int, int, int, int]]:
    """框往外擴 grow 倍、夾在畫面內、丟掉面積 0 的；回傳整數 (x1, y1, x2, y2)。"""
    rects: list[tuple[int, int, int, int]] = []
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=float).reshape(-1, 4):
        w, h = x2 - x1, y2 - y1
        ex1 = int(np.floor(max(0.0, x1 - w * grow / 2)))
        ey1 = int(np.floor(max(0.0, y1 - h * grow / 2)))
        ex2 = int(np.ceil(min(float(width), x2 + w * grow / 2)))
        ey2 = int(np.ceil(min(float(height), y2 + h * grow / 2)))
        if ex2 > ex1 and ey2 > ey1:
            rects.append((ex1, ey1, ex2, ey2))
    return rects


def apply_mask(
    frame: np.ndarray,
    rects: Iterable[tuple[int, int, int, int]],
    style: str,
    shape: str,
    blocks: int = MOSAIC_BLOCKS,
) -> None:
    """原地遮蔽 frame（H×W×3）的每個 rect。框外的像素不動。"""
    for x1, y1, x2, y2 in rects:
        roi = frame[y1:y2, x1:x2]
        w, h = x2 - x1, y2 - y1
        if style == "fill":
            new = np.empty_like(roi)
            new[:] = FILL_COLOR
        elif w < blocks or h < blocks:
            # 框比 6×6 格還小時縮放放大幾乎等於原像素，等於沒遮：改填色塊
            new = np.empty_like(roi)
            new[:] = FILL_COLOR
        else:
            small = cv2.resize(roi, (blocks, blocks), interpolation=cv2.INTER_AREA)
            new = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        if shape == "ellipse":
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(mask, ((w / 2, h / 2), (w, h), 0), 255, -1)
            np.copyto(roi, new, where=mask[:, :, None].astype(bool))
        else:
            roi[:] = new


def mask_frames(
    frames: Iterable[np.ndarray],
    detect: Callable[[np.ndarray], np.ndarray],
    args: argparse.Namespace,
) -> Iterator[tuple[np.ndarray, int]]:
    """逐格偵測、遮蔽後 yield (畫面, 這格遮了幾個框)；detect(frame) 回傳 (N, 4) 的 xyxy 框。"""
    history: list[np.ndarray] = []
    for frame in frames:
        h, w = frame.shape[:2]
        boxes = np.asarray(detect(frame), dtype=float).reshape(-1, 4)
        history.append(boxes)
        history = history[-(args.hold + 1):]
        rects = expand_boxes(window_boxes(history, args.hold), args.grow, w, h)
        apply_mask(frame, rects, args.style, args.shape)
        yield frame, len(rects)


def check_head_class(names: dict[int, str] | list[str]) -> None:
    """權重的第 0 類不是 head 就中止（拿到 COCO 權重會整支影片都沒遮）。"""
    first = names[0] if not isinstance(names, dict) else names.get(0)
    if first != "head":
        raise SystemExit(
            f"權重的第 0 類是 {first!r}，不是 'head'；這支工具只收 CrowdHuman "
            f"head 權重（實際類別：{names}）"
        )


def encoder_args(
    out_path: Path, width: int, height: int, fps: float, encoder: str
) -> list[str]:
    """ffmpeg 指令：stdin 收 BGR 原始畫面，輸出 yuv420p／bt709 的 H.265，不含聲音。"""
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-color_range", "tv",
        "-an",
    ]
    if encoder == "hevc_nvenc":
        cmd += ["-c:v", "hevc_nvenc", "-preset", "p5"]
    else:
        cmd += ["-c:v", "libx265", "-preset", "medium", "-x265-params", "log-level=error"]
    cmd += ["-tag:v", "hvc1", str(out_path)]
    return cmd


def _read_frames(cap: cv2.VideoCapture, count: int | None) -> Iterator[np.ndarray]:
    n = 0
    while count is None or n < count:
        ok, frame = cap.read()
        if not ok:
            return
        n += 1
        yield frame


def _fail(message: str, summary: dict) -> int:
    print(f"失敗：{message}", file=sys.stderr)
    print(json.dumps({**summary, "ok": False, "error": message}, ensure_ascii=False))
    return 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary: dict = {"output": str(args.output)}
    if not args.input.is_file():
        return _fail(f"讀不到輸入影片：{args.input}", summary)
    if not args.weights.is_file():
        return _fail(f"權重檔不存在：{args.weights}", summary)
    if args.output.resolve() == args.input.resolve() or (
        args.output.exists() and args.output.samefile(args.input)  # 含 hardlink
    ):
        return _fail(f"輸出不能和輸入是同一個檔案（會蓋掉原片）：{args.input}", summary)

    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        return _fail(f"無法開啟影片：{args.input}", summary)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if width <= 0 or height <= 0 or fps <= 0:
        return _fail(f"影片資訊讀不到（{width}x{height}，{fps} fps）", summary)
    if args.start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    count = None if args.duration is None else round(args.duration * fps)

    from ultralytics import YOLO  # 重，放這裡讓純函式的測試不必載入

    model = YOLO(str(args.weights))
    try:
        check_head_class(model.names)
    except SystemExit as exc:
        return _fail(str(exc), summary)

    def detect(frame: np.ndarray) -> np.ndarray:
        res = model.predict(
            frame, classes=[0], conf=args.conf, imgsz=args.imgsz, verbose=False
        )[0]
        return res.boxes.xyxy.cpu().numpy()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cmd = encoder_args(args.output, width, height, fps, args.encoder)
    try:
        ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    except FileNotFoundError:
        return _fail("找不到 ffmpeg，請先安裝", summary)

    print(
        f"輸入：{args.input}（{width}×{height}，{fps:g} fps），"
        f"從第 {args.start:g} 秒起"
        + ("" if count is None else f"，共 {count} 格")
    )
    print(
        f"遮法：{'色塊' if args.style == 'fill' else '馬賽克'}、"
        f"{'方形' if args.shape == 'rect' else '橢圓'}、"
        + (f"疊前 {args.hold} 格的框" if args.hold else "不疊框")
        + f"、框外擴 {args.grow:.0%}"
    )
    t0 = time.perf_counter()
    frames = rects_total = 0
    error: str | None = None
    interrupted: BaseException | None = None
    try:
        assert ff.stdin is not None
        for out, n_rects in mask_frames(_read_frames(cap, count), detect, args):
            ff.stdin.write(out.tobytes())
            frames += 1
            rects_total += n_rects
    except BrokenPipeError:
        pass  # ffmpeg 自己先結束了，原因看下面的結束碼
    except BaseException as exc:  # 偵測當掉、Ctrl-C 也要收掉 ffmpeg、清掉半截輸出
        error = f"處理第 {frames + 1} 格時出錯：{type(exc).__name__}: {exc}"
        interrupted = exc if not isinstance(exc, Exception) else None
    finally:
        cap.release()
        if ff.stdin and not ff.stdin.closed:
            try:
                ff.stdin.close()
            except BrokenPipeError:
                pass
        code = ff.wait()
    summary["frames"] = frames
    if error is None and code != 0:
        error = f"ffmpeg 結束碼 {code}"
    if error is None and frames == 0:
        error = "沒有讀到任何畫面"
    if error is None and count is not None and frames < count:
        summary["requested_frames"] = count
        error = f"只讀到 {frames} 格，要求 {count} 格（影片太短或檔案被截斷）"
    if error is not None:
        try:
            args.output.unlink(missing_ok=True)  # 半截或不完整的輸出不能留著被當成遮好的片
        except OSError as exc:
            error += f"（輸出檔 {args.output} 沒刪掉：{exc}，請不要使用它）"
        code = _fail(error, summary)
        if interrupted is not None:
            raise interrupted  # Ctrl-C 照常中止程式
        return code

    elapsed = time.perf_counter() - t0
    per_frame = rects_total / frames
    print(f"輸出：{args.output}（H.265，yuv420p，bt709，不含聲音）")
    print(f"平均每格遮 {per_frame:.0f} 個框；耗時 {elapsed:.0f} 秒")
    print(json.dumps(
        {"frames": frames, "rects_per_frame": round(per_frame, 1),
         "output": str(args.output), "ok": True},
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())

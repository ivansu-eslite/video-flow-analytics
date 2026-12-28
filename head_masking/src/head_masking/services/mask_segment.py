"""把一支影片遮好：解碼 → 畫馬賽克 → 壓縮，三段各一條執行緒。

PyAV 與 OpenCV 執行時會放開 GIL，三段因此真的能同時跑。
"""

import signal
import threading
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue

import cv2
from vfa_observability import StructuredLogger

from head_masking.config.constants import HISTORY_FRAMES
from head_masking.services.head_boxes import HeadBoxesError, SegmentHeads, load_segment_heads
from head_masking.services.mosaic import mask_frame, split_planes
from head_masking.services.video_io import (
    PIXEL_FORMAT,
    Device,
    Frame,
    MaskedVideoWriter,
    SourceVideo,
)

logger = StructuredLogger(component="mask_segment")

# 兩段之間最多堆幾格：4K 一格約 12 MB，太多會吃光記憶體
_QUEUE_FRAMES = 8
_POLL_SECONDS = 0.2
_END = None


@dataclass(frozen=True)
class SegmentJob:
    """一支影片的工作。

    Attributes:
        source: 原片路徑。
        output: 遮好的影片要放哪裡。
        tmp: 做到一半時寫的檔，成功才改名成 `output`。
        head_boxes: 當天的 `head_boxes.parquet`。
        camera_id: 攝影機的 `stream_dirname`。
        device: `"gpu"` 或 `"cpu"`。
    """

    source: Path
    output: Path
    tmp: Path
    head_boxes: Path
    camera_id: str
    device: Device


class InputsReplacedError(RuntimeError):
    """遮蔽途中人頭框或原片被換掉，做好的影片不能算數。"""


class _Stopped(Exception):
    """別段出錯了，這一段跟著停。"""


class _Pipeline:
    """用有上限的 queue 串起三段；任一段出錯，其他段停下、錯誤往外拋。"""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._errors: list[BaseException] = []
        self.busy_seconds: dict[str, float] = {}

    def put(self, queue: Queue, item) -> None:
        while not self._stop.is_set():
            try:
                return queue.put(item, timeout=_POLL_SECONDS)
            except Full:
                continue
        raise _Stopped

    def drain(self, queue: Queue) -> Iterator:
        while not self._stop.is_set():
            try:
                item = queue.get(timeout=_POLL_SECONDS)
            except Empty:
                continue
            if item is _END:
                return
            yield item
        raise _Stopped

    def run(self, stages: dict) -> None:
        def guarded(name, stage):
            self.busy_seconds[name] = 0.0
            try:
                stage()
            except _Stopped:
                pass
            except BaseException as exc:
                self._errors.append(exc)
                self._stop.set()

        threads = [
            threading.Thread(target=guarded, args=item, name=item[0]) for item in stages.items()
        ]
        for thread in threads:
            thread.start()
        try:
            for thread in threads:
                thread.join()
        except BaseException:  # Ctrl+C：先讓三段停下，不然它們會繼續寫檔
            self._stop.set()
            for thread in threads:
                thread.join()
            raise
        if self._errors:
            raise self._errors[0]


def _transcode(
    job: SegmentJob, source: SourceVideo, writer: MaskedVideoWriter, heads: SegmentHeads
) -> tuple[int, dict[str, float]]:
    """跑完三段，回傳寫出的格數與各段實際花掉的秒數。"""
    pipeline = _Pipeline()
    decoded: Queue = Queue(_QUEUE_FRAMES)
    masked: Queue = Queue(_QUEUE_FRAMES)
    expected = len(heads.per_frame)
    pixel_format = PIXEL_FORMAT[job.device]
    written = 0

    def timed(name, call, *args):
        start = time.perf_counter()
        result = call(*args)
        pipeline.busy_seconds[name] += time.perf_counter() - start
        return result

    def decode() -> None:
        frames = source.frames()
        while (frame := timed("decode", next, frames, _END)) is not _END:
            pipeline.put(decoded, frame)
        pipeline.put(decoded, _END)

    def mask() -> None:
        # 每支影片從空的開始：相鄰兩支之間可能有空檔，前一支的位置不可靠
        history: deque = deque(maxlen=HISTORY_FRAMES + 1)
        for index, frame in enumerate(pipeline.drain(decoded)):
            if index >= expected:
                raise HeadBoxesError(f"影片比人頭框多：第 {index} 格沒有紀錄（共 {expected} 格）。")
            history.append(heads.per_frame[index])
            timed("mask", mask_frame, split_planes(frame.image, pixel_format), history)
            pipeline.put(masked, frame)
        pipeline.put(masked, _END)

    def encode() -> None:
        nonlocal written
        frame: Frame
        for frame in pipeline.drain(masked):
            timed("encode", writer.write, frame)
            written += 1

    pipeline.run({"decode": decode, "mask": mask, "encode": encode})
    return written, pipeline.busy_seconds


def _identity(*paths: Path) -> list[tuple[int, int, int]]:
    """這幾個檔此刻是哪一份；檔案被換掉或改寫就會不同。"""
    return [(s.st_ino, s.st_size, s.st_mtime_ns) for s in (p.stat() for p in paths)]


def mask_segment(job: SegmentJob) -> int:
    """遮好一支影片；資料對不上就不留下任何輸出。

    Returns:
        寫出的格數。

    Raises:
        HeadBoxesError: 人頭框沒有這支影片，或格數、尺寸不符。
        InputsReplacedError: 途中有人換掉人頭框或原片。
    """
    # 每顆頭只有幾萬個像素，OpenCV 自己再開執行緒只會互搶
    cv2.setNumThreads(1)
    started = time.perf_counter()
    try:
        inputs = _identity(job.head_boxes, job.source)
        heads = load_segment_heads(job.head_boxes, job.camera_id, job.source.name)
        source = SourceVideo(job.source, job.device)
        try:
            if (source.width, source.height) != (heads.width, heads.height):
                raise HeadBoxesError(
                    f"影片是 {source.width}×{source.height}，人頭框記的是"
                    f" {heads.width}×{heads.height}，位置對不上。"
                )
            job.tmp.parent.mkdir(parents=True, exist_ok=True)
            writer = MaskedVideoWriter(
                job.tmp, job.source.suffix.removeprefix("."), source, job.device
            )
            try:
                written, busy = _transcode(job, source, writer, heads)
            except BaseException:
                writer.abort()
                raise
            writer.close()
        finally:
            source.close()
        if written != len(heads.per_frame):
            raise HeadBoxesError(
                f"影片有 {written} 格、人頭框有 {len(heads.per_frame)} 格，對不上。"
            )
        # 輸出的修改時間是做完的時刻，會比途中換上的新人頭框還新；不在這裡擋，下次執行會
        # 把這支用舊框遮的影片當成已經做好
        if _identity(job.head_boxes, job.source) != inputs:
            raise InputsReplacedError("遮蔽途中人頭框或原片被換掉了，請重跑一次。")
        job.tmp.replace(job.output)
    except BaseException:
        job.tmp.unlink(missing_ok=True)
        raise
    elapsed = time.perf_counter() - started
    logger.info(
        "影片已遮好",
        camera_id=job.camera_id,
        segment=job.source.name,
        device=job.device,
        frames=written,
        elapsed_seconds=round(elapsed, 1),
        ms_per_frame=round(elapsed / written * 1000, 2),
        **{f"{name}_ms": round(s / written * 1000, 2) for name, s in busy.items()},
    )
    return written


def run_segment_job(job: SegmentJob) -> None:
    """子進程的進入點：失敗時記下原因，以非 0 的結束碼告訴主進程。"""
    # polars 載入時會換掉 Ctrl+C 的處理方式，等執行緒時就不會被叫醒；換回 Python 的
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        mask_segment(job)
    except Exception as exc:
        logger.error(
            "這支影片沒有產出",
            camera_id=job.camera_id,
            segment=job.source.name,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise SystemExit(1) from None

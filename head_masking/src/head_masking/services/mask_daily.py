"""把一天的影片逐支遮好。

每支影片用一個獨立的進程做、看結束碼判成敗。不用 `ProcessPoolExecutor`：其中一個工作
進程當掉（例如顯示卡記憶體不夠）會讓還沒做的影片全部跟著失敗。
"""

import datetime
import fcntl
import multiprocessing as mp
import os
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from vfa_observability import StructuredLogger
from vfa_registry import load_registry

from head_masking.config.constants import (
    HEAD_BOXES_FILENAME,
    LOCK_FILENAME,
    MASKED_DIRNAME,
    OUTPUT_ROOT,
    TMP_SUFFIX,
)
from head_masking.services.head_boxes import recorded_segments, require_columns
from head_masking.services.mask_segment import SegmentJob, run_segment_job
from head_masking.services.segments import list_segments
from head_masking.services.video_io import choose_device

logger = StructuredLogger(component="mask_daily")


@dataclass
class MaskResult:
    """一天的結果，三個清單都是輸出路徑。

    Attributes:
        done: 這次遮好的。
        skipped: 上次已經做好、這次不必重做的。
        failed: 沒有產出的。
    """

    done: list[Path] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)
    failed: list[Path] = field(default_factory=list)


@contextmanager
def _exclusive(masked_dir: Path) -> Iterator[None]:
    """同一天只准一個執行；鎖在進程結束時由系統釋放。"""
    masked_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(masked_dir / LOCK_FILENAME, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"{masked_dir} 正有另一個執行在寫，這次中止。") from exc
        yield
    finally:
        os.close(fd)


def _up_to_date(job: SegmentJob, recorded: set[tuple[str, str]]) -> bool:
    """輸出比人頭框和原片都新、而且人頭框仍有這支影片，才算做過了。"""
    if not job.output.exists() or (job.camera_id, job.source.name) not in recorded:
        return False
    made_at = job.output.stat().st_mtime_ns
    return made_at > max(job.head_boxes.stat().st_mtime_ns, job.source.stat().st_mtime_ns)


class _Workers:
    """同時最多 `limit` 個進程，一支影片一個。"""

    def __init__(self, limit: int, target: Callable[[SegmentJob], None]):
        self._limit = limit
        self._target = target
        # spawn：主進程有好幾條執行緒，fork 出去的子進程可能卡在繼承來的鎖上
        self._context = mp.get_context("spawn")
        self._lock = threading.Lock()
        self._running: set = set()
        self._cancelled = False

    def _run_one(self, job: SegmentJob) -> bool:
        process = self._context.Process(target=self._target, args=(job,), daemon=True)
        with self._lock:
            if self._cancelled:
                return False
            process.start()
            self._running.add(process)
        # 沒有時限：壓縮或顯示卡驅動若整個卡死，這裡會一直等（見 README「已知限制」）
        process.join()
        with self._lock:
            self._running.discard(process)
        if process.exitcode != 0:
            # 進程被系統砍掉時來不及自己收拾；改名之後才當掉的，成品也不留，免得回報失敗
            # 卻有檔案、下次又被當成做好了
            job.tmp.unlink(missing_ok=True)
            job.output.unlink(missing_ok=True)
            logger.error(
                "影片處理失敗",
                camera_id=job.camera_id,
                segment=job.source.name,
                exitcode=process.exitcode,
            )
        return process.exitcode == 0

    def run(self, jobs: list[SegmentJob]) -> list[bool]:
        with ThreadPoolExecutor(max_workers=self._limit) as pool:
            try:
                return list(pool.map(self._run_one, jobs))
            except BaseException:
                with self._lock:
                    self._cancelled = True
                    for process in self._running:
                        process.terminate()
                raise


def mask_daily(
    date: datetime.date,
    bucket_dir: str,
    camera_ids: list[str] | None = None,
    device: str = "auto",
    workers: int = 2,
    run_job: Callable[[SegmentJob], None] = run_segment_job,
) -> MaskResult:
    """把某一天的影片遮好，放在 `outputs/<bucket>/<日期>/masked/`。

    Args:
        date: 要處理的日期。
        bucket_dir: 原片所在的 bucket 根目錄。
        camera_ids: 要處理的攝影機；`None` 或空清單代表全部。
        device: `"auto"`、`"gpu"` 或 `"cpu"`，見 `choose_device`。
        workers: 同時處理幾支影片。
        run_job: 子進程要執行的函式，測試時替換。

    Returns:
        做好、跳過與失敗的清單。個別影片失敗不會拋錯，其他支照做。

    Raises:
        FileNotFoundError: 這一天沒有人頭框檔。
        ValueError: 人頭框檔缺欄，或有攝影機這一天沒有任何影片。
        RuntimeError: 同一天已有另一個執行，或指定用顯示卡卻開不起來。
    """
    bucket_path = Path(bucket_dir)
    registry = load_registry(bucket_path)
    day_dir = OUTPUT_ROOT / bucket_path.name / date.isoformat()
    head_boxes = day_dir / HEAD_BOXES_FILENAME
    masked_dir = day_dir / MASKED_DIRNAME
    require_columns(head_boxes)

    sources: list[tuple[str, Path]] = []
    for camera in registry.resolve_cameras(camera_ids):
        name = camera.stream_dirname
        found = list_segments(bucket_path, name, date, registry.storage.file_ext)
        if not found:
            raise ValueError(f"{name} 在 {date} 沒有任何影片")
        sources += [(name, path) for path in found]

    with _exclusive(masked_dir):
        for leftover in masked_dir.glob(f"*/*{TMP_SUFFIX}"):
            leftover.unlink()
        recorded = recorded_segments(head_boxes)
        result = MaskResult()
        pending: list[SegmentJob] = []
        for name, path in sources:
            output = masked_dir / name / path.name
            job = SegmentJob(
                source=path,
                output=output,
                # 帶進程編號：主進程被強制結束時，還沒停的子進程不會跟下一次執行寫到同一個檔
                tmp=output.with_name(f"{output.name}.{os.getpid()}{TMP_SUFFIX}"),
                head_boxes=head_boxes,
                camera_id=name,
                device="cpu",
            )
            if _up_to_date(job, recorded):
                result.skipped.append(output)
                continue
            # 先刪舊的：這次若失敗，留著上次的檔會讓人以為是這次做好的
            output.unlink(missing_ok=True)
            pending.append(job)
        if pending:
            chosen = choose_device(device, [job.source for job in pending])
            logger.info(
                "開始遮蔽",
                device=chosen,
                workers=workers,
                segments=len(pending),
                skipped=len(result.skipped),
            )
            pending = [
                SegmentJob(**{**vars(job), "device": chosen}) for job in pending
            ]
            for job, ok in zip(pending, _Workers(workers, run_job).run(pending), strict=True):
                (result.done if ok else result.failed).append(job.output)

    logger.info(
        "遮蔽結束",
        done=len(result.done),
        skipped=len(result.skipped),
        failed=len(result.failed),
    )
    if result.failed:
        logger.error(
            "這些影片沒有產出", segments=[f"{p.parent.name}/{p.name}" for p in result.failed]
        )
    return result

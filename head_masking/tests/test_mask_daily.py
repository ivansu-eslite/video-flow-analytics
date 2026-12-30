"""一整天：一支出事不影響其他支、舊的輸出不會被當成新的、同一天不能同時跑兩份、
中止時立刻停。

讀片、畫馬賽克、壓縮用 CPU 的替身（見 `software_video.py`），排程與中止是正式程式。
"""

import fcntl
import functools
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import DAY, day_dir, head_rows, source_path, write_heads, write_video
from software_video import use_software

from head_masking.services.head_boxes import HeadBoxesMissingError
from head_masking.services.mask_daily import mask_daily
from head_masking.services.mask_segment import SegmentJob, run_segment_job
from head_masking.services.segments import list_segments
from head_masking.services.video_io import require_gpu

_FRAMES = 6
_VIDEOS = [
    ("loc_cam001", "010000.000Z.mkv"),
    ("loc_cam001", "010500.000Z.mkv"),
    ("loc_cam002", "010000.000Z.mkv"),
    ("loc_cam002", "010500.000Z.mkv"),
]


def _software_job(job: SegmentJob) -> None:
    """正式的一支影片，只是不用顯示卡；要放在模組層才能送進子進程。"""
    use_software()
    run_segment_job(job)


def _die_on_the_second_video(job: SegmentJob) -> None:
    """模擬顯示卡記憶體不夠時整個進程被系統砍掉。"""
    if (job.camera_id, job.source.name) == _VIDEOS[1]:
        job.tmp.parent.mkdir(parents=True, exist_ok=True)
        job.tmp.write_bytes(b"half")
        os.kill(os.getpid(), signal.SIGKILL)
    _software_job(job)


def _note_order(order: Path, job: SegmentJob) -> None:
    with order.open("a") as file:
        file.write(f"{job.camera_id}/{job.source.name}\n")


def _crash_after_finishing(job: SegmentJob) -> None:
    """成品已經改名，收尾時才當掉。"""
    _software_job(job)
    os.kill(os.getpid(), signal.SIGKILL)


# 正式的 main，不用顯示卡，並把每一格的壓縮拖慢，讓影片做不完
_SLOW_MAIN = """
import functools, sys, time
sys.path.insert(0, TESTS)
from software_video import use_software
from head_masking import main as entry
from head_masking.services import mask_segment
from head_masking.services.mask_daily import mask_daily

def slow_job(job):
    use_software()
    write = mask_segment.MaskedVideoWriter.write
    def slow_write(self, frame):
        time.sleep(1)
        write(self, frame)
    mask_segment.MaskedVideoWriter.write = slow_write
    mask_segment.run_segment_job(job)

if __name__ == "__main__":
    entry.mask_daily = functools.partial(
        mask_daily, run_job=slow_job, probe=lambda path: True
    )
    entry.main()
""".replace("TESTS", repr(str(Path(__file__).parent)))


def _write_all_heads(root: Path, videos=_VIDEOS, frames: int = _FRAMES) -> None:
    rows = [row for camera, segment in videos for row in head_rows(camera, segment, frames)]
    write_heads(day_dir(root) / "head_boxes.parquet", rows)


@pytest.fixture
def day(workspace) -> Path:
    for camera, segment in _VIDEOS:
        write_video(source_path(workspace, camera, segment), _FRAMES)
    _write_all_heads(workspace)
    return workspace


def _run(root: Path, run_job=_software_job, probe=lambda path: True, **kwargs):
    return mask_daily(DAY, str(root / "bucket_test"), run_job=run_job, probe=probe, **kwargs)


def _masked(root: Path) -> set[tuple[str, str]]:
    return {
        (p.parent.name, p.name) for p in (day_dir(root) / "masked").glob("*/*") if p.is_file()
    }


def test_a_killed_worker_does_not_take_the_others_down(day):
    result = _run(day, run_job=_die_on_the_second_video)

    assert _masked(day) == set(_VIDEOS) - {_VIDEOS[1]}
    assert [(p.parent.name, p.name) for p in result.failed] == [_VIDEOS[1]]
    assert len(result.done) == 3


def test_a_crash_after_the_rename_still_counts_as_failed(day):
    """回報失敗就不能留著檔案，否則下次會被當成做好了。"""
    result = _run(day, camera_ids=["cam001"], run_job=_crash_after_finishing)

    assert len(result.failed) == 2
    assert _masked(day) == set()


@pytest.mark.parametrize("how", ["ctrl_c", "ctrl_c_main_only", "kill"])
def test_stopping_does_not_wait_for_the_current_videos(workspace, how):
    """Ctrl+C 通常送給整組進程、`kill` 只送給主進程，都要立刻停、不留子進程與殘檔。

    另外只對主進程送 Ctrl+C：送給整組時，子進程一結束主進程就會醒來，看不出主進程自己
    有沒有處理。
    """
    frames = 60
    for camera, segment in _VIDEOS:
        write_video(source_path(workspace, camera, segment), frames)
    _write_all_heads(workspace, frames=frames)
    script = workspace / "slow_main.py"
    script.write_text(_SLOW_MAIN, encoding="utf-8")
    env = os.environ | {
        "INPUT__BUCKET_DIR": str(workspace / "bucket_test"),
        "INPUT__DATE": DAY.isoformat(),
        "MASK__WORKERS": "2",
    }
    process = subprocess.Popen(
        [sys.executable, str(script)], env=env, start_new_session=True, stderr=subprocess.DEVNULL
    )
    try:
        # 正常約 10 秒：每格拖慢 1 秒，壓到約第 9 格檔案才出現。只防測試卡死；機器更慢再放寬
        deadline = time.monotonic() + 60
        while len(list((day_dir(workspace) / "masked").glob("*/*.tmp"))) < 2:
            assert process.poll() is None and time.monotonic() < deadline, "還沒開工就結束了"
            time.sleep(0.05)
        if how == "ctrl_c":
            os.killpg(process.pid, signal.SIGINT)
        elif how == "ctrl_c_main_only":
            os.kill(process.pid, signal.SIGINT)
        else:
            process.terminate()
        # 一支要跑 60 秒以上，等得到就代表沒有等它做完
        assert process.wait(timeout=20) != 0
        # 子進程在主進程結束前就該收完，這裡只容許系統晚一點回收；機器更慢再放寬
        deadline = time.monotonic() + 10
        while _group_alive(process.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _group_alive(process.pid), "還有子進程在跑"
    finally:
        if _group_alive(process.pid):
            os.killpg(process.pid, signal.SIGKILL)
    assert _masked(workspace) == set()


def _group_alive(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def test_finished_videos_are_skipped_and_failed_ones_retried(day):
    _run(day, run_job=_die_on_the_second_video)

    again = _run(day)

    assert len(again.skipped) == 3
    assert [(p.parent.name, p.name) for p in again.done] == [_VIDEOS[1]]
    assert _masked(day) == set(_VIDEOS)


def test_an_old_output_does_not_survive_missing_heads(day):
    """重跑偵測後少了某支影片：上次遮好的那份也要消失，否則會被當成這次做好的。"""
    _run(day)
    _write_all_heads(day, videos=_VIDEOS[:3])

    result = _run(day)

    assert _masked(day) == set(_VIDEOS[:3])
    assert [(p.parent.name, p.name) for p in result.failed] == [_VIDEOS[3]]


def test_new_heads_mean_every_video_is_redone(day):
    _run(day)
    _write_all_heads(day)

    assert len(_run(day).done) == len(_VIDEOS)


def test_a_replaced_source_is_redone(day):
    """原片換成較長的版本，舊輸出要刪；格數對不上所以這次不產出。"""
    _run(day)
    write_video(source_path(day, *_VIDEOS[0]), _FRAMES + 3)

    assert len(_run(day).failed) == 1
    assert _masked(day) == set(_VIDEOS[1:])


def test_a_second_run_on_the_same_day_is_refused(day):
    masked = day_dir(day) / "masked"
    masked.mkdir()
    with open(masked / ".lock", "w") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError):
            _run(day)

    assert _masked(day) == set()


def test_leftovers_of_a_killed_run_are_cleared(day):
    leftover = day_dir(day) / "masked" / "loc_cam001" / "010000.000Z.mkv.1.tmp"
    leftover.parent.mkdir(parents=True)
    leftover.write_bytes(b"half")

    _run(day)

    assert _masked(day) == set(_VIDEOS)


def test_a_day_without_heads_says_what_to_do(day):
    (day_dir(day) / "head_boxes.parquet").unlink()

    with pytest.raises(HeadBoxesMissingError):
        _run(day)


def test_a_camera_without_videos_is_reported(day):
    for path in source_path(day, *_VIDEOS[2]).parent.iterdir():
        path.unlink()

    with pytest.raises(ValueError):
        _run(day)
    assert len(_run(day, camera_ids=["cam001"]).done) == 2


def test_segments_are_listed_by_the_bucket_layout(tmp_path):
    """這條規則 video_analyze 也有一份，路徑寫死在這裡才看得出哪邊被改了。"""
    folder = tmp_path / "loc_cam001" / "2026" / "08" / "01"
    folder.mkdir(parents=True)
    for name in ("020000.000Z.mkv", "010000.000Z.mkv", "note.txt"):
        (folder / name).touch()

    found = list_segments(tmp_path, "loc_cam001", DAY, "mkv")

    assert [p.name for p in found] == ["010000.000Z.mkv", "020000.000Z.mkv"]
    assert list_segments(tmp_path, "loc_cam002", DAY, "mkv") == []


def test_nothing_is_made_when_the_gpu_does_not_work(day):
    """開工前就停：上次留下的舊檔也不能留著，免得被當成這次做好的。"""
    _run(day)
    _write_all_heads(day)

    with pytest.raises(RuntimeError):
        _run(day, probe=lambda path: False)

    assert _masked(day) == set()


def test_the_gpu_is_tried_with_a_good_video(day):
    """排最前面的是壞檔或不支援的格式時改拿下一支試，不能因此判定顯示卡不能用。"""
    good = source_path(day, *_VIDEOS[0])
    broken, ten_bit = day / "broken.mkv", day / "ten_bit.mkv"
    broken.write_bytes(b"not a video")
    write_video(ten_bit, frames=2, pixel_format="yuv420p10le")
    probed: list[Path] = []

    require_gpu([broken, ten_bit, good], lambda path: probed.append(path) or True)
    assert probed == [good]

    # 沒有一支能試是影片的問題，不能報成顯示卡不能用
    require_gpu([broken, ten_bit], lambda path: False)


def test_an_unsupported_pixel_format_only_fails_that_video(day):
    """10-bit 的畫面照 8-bit 畫，馬賽克會畫錯地方。"""
    odd = _VIDEOS[0]
    write_video(source_path(day, *odd), _FRAMES, pixel_format="yuv420p10le")
    _write_all_heads(day)

    result = _run(day)

    assert [(p.parent.name, p.name) for p in result.failed] == [odd]
    assert _masked(day) == set(_VIDEOS) - {odd}


def test_big_videos_go_first(day):
    """4K 最後才開工的話，其他支都做完了還要等它。"""
    order = day / "order.txt"
    big = _VIDEOS[2]
    write_video(source_path(day, *big), _FRAMES * 5)
    _write_all_heads(day)

    _run(day, run_job=functools.partial(_note_order, order), workers=1)

    assert order.read_text().split()[0] == "/".join(big)

"""一整天：一支出事不影響其他支、舊的輸出不會被當成新的、同一天不能同時跑兩份。"""

import fcntl
import os
import signal
from pathlib import Path

import pytest
from conftest import DAY, day_dir, head_rows, source_path, write_heads, write_video

from head_masking.services.mask_daily import mask_daily
from head_masking.services.mask_segment import SegmentJob, run_segment_job
from head_masking.services.segments import list_segments
from head_masking.services.video_io import choose_device

_FRAMES = 6
_VIDEOS = [
    ("loc_cam001", "010000.000Z.mkv"),
    ("loc_cam001", "010500.000Z.mkv"),
    ("loc_cam002", "010000.000Z.mkv"),
    ("loc_cam002", "010500.000Z.mkv"),
]


def _die_on_the_second_video(job: SegmentJob) -> None:
    """模擬顯示卡記憶體不夠時整個進程被系統砍掉；要放在模組層才能送進子進程。"""
    if (job.camera_id, job.source.name) == _VIDEOS[1]:
        job.tmp.parent.mkdir(parents=True, exist_ok=True)
        job.tmp.write_bytes(b"half")
        os.kill(os.getpid(), signal.SIGKILL)
    run_segment_job(job)


def _write_all_heads(root: Path, videos=_VIDEOS, frames: int = _FRAMES) -> None:
    rows = [row for camera, segment in videos for row in head_rows(camera, segment, frames)]
    write_heads(day_dir(root) / "head_boxes.parquet", rows)


@pytest.fixture
def day(workspace) -> Path:
    for camera, segment in _VIDEOS:
        write_video(source_path(workspace, camera, segment), _FRAMES)
    _write_all_heads(workspace)
    return workspace


def _run(root: Path, **kwargs):
    return mask_daily(DAY, str(root / "bucket_test"), device="cpu", **kwargs)


def _masked(root: Path) -> set[tuple[str, str]]:
    return {
        (p.parent.name, p.name) for p in (day_dir(root) / "masked").glob("*/*") if p.is_file()
    }


def test_a_killed_worker_does_not_take_the_others_down(day):
    result = _run(day, run_job=_die_on_the_second_video)

    assert _masked(day) == set(_VIDEOS) - {_VIDEOS[1]}
    assert [(p.parent.name, p.name) for p in result.failed] == [_VIDEOS[1]]
    assert len(result.done) == 3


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
        with pytest.raises(RuntimeError, match="另一個執行"):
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

    with pytest.raises(FileNotFoundError, match="重跑 video_analyze"):
        _run(day)


def test_a_camera_without_videos_is_reported(day):
    for path in source_path(day, *_VIDEOS[2]).parent.iterdir():
        path.unlink()

    with pytest.raises(ValueError, match="loc_cam002"):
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


def test_device_choice(day):
    good = source_path(day, *_VIDEOS[0])
    broken = day / "broken.mkv"
    broken.write_bytes(b"not a video")
    probed: list[Path] = []

    def probe(result: bool):
        return lambda path: probed.append(path) or result

    assert choose_device("cpu", [good], probe(True)) == "cpu"
    assert probed == []
    assert choose_device("auto", [good], probe(True)) == "gpu"
    assert choose_device("auto", [good], probe(False)) == "cpu"
    assert choose_device("gpu", [good], probe(True)) == "gpu"
    with pytest.raises(RuntimeError, match="開不起來"):
        choose_device("gpu", [good], probe(False))
    # 第一支是壞檔時改拿下一支試，不能因此判定顯示卡不能用
    probed.clear()
    assert choose_device("auto", [broken, good], probe(True)) == "gpu"
    assert probed == [good]

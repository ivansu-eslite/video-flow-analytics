"""一支影片從頭到尾：輸出的規格、補前 3 格的邊界、資料不符時不留東西。

讀片、畫馬賽克、壓縮用 CPU 的替身（見 `software_video.py`），流程是正式程式；真的用顯示卡的
在 `test_gpu.py`。
"""

from pathlib import Path

import av
import numpy as np
import pytest
from conftest import HEIGHT, WIDTH, head_rows, pts_of, write_heads, write_video
from software_video import use_software

from head_masking.services import mask_segment as ms
from head_masking.services.head_boxes import HeadBoxesError
from head_masking.services.mask_segment import SegmentJob, mask_segment
from head_masking.services.video_io import MaskedVideoWriter

_CAMERA = "loc_cam001"
_BOX = (40, 30, 80, 70)


def _job(root: Path, name: str = "a.mkv") -> SegmentJob:
    output = root / "masked" / name
    return SegmentJob(
        source=root / name,
        output=output,
        tmp=output.with_name(name + ".tmp"),
        head_boxes=root / "head_boxes.parquet",
        camera_id=_CAMERA,
    )


@pytest.fixture(autouse=True)
def _software(monkeypatch):
    use_software(monkeypatch.setattr)


@pytest.fixture
def written(monkeypatch) -> list[np.ndarray]:
    """攔下送進編碼器的影格：壓縮有失真，只有壓縮前比得出「其他像素不變」。"""
    images: list[np.ndarray] = []
    real_write = MaskedVideoWriter.write

    def _recording_write(self, frame):
        images.append(frame.to_ndarray())
        real_write(self, frame)

    monkeypatch.setattr(MaskedVideoWriter, "write", _recording_write)
    return images


def _decoded(path: Path) -> list[np.ndarray]:
    with av.open(str(path)) as container:
        return [frame.to_ndarray() for frame in container.decode(video=0)]


def _leftovers(root: Path) -> list[Path]:
    return [p for p in (root / "masked").rglob("*") if p.is_file()]


def test_output_matches_the_source_format(tmp_path):
    write_video(tmp_path / "a.mkv", frames=23)
    write_heads(tmp_path / "head_boxes.parquet", head_rows(_CAMERA, "a.mkv", 23, {5: [_BOX]}))
    job = _job(tmp_path)

    assert mask_segment(job) == 23

    with av.open(str(job.output)) as container:
        assert [s.type for s in container.streams] == ["video"]
        stream = container.streams.video[0]
        assert stream.codec_context.name == "hevc"
        assert (stream.width, stream.height) == (WIDTH, HEIGHT)
        assert stream.codec_context.colorspace == 1  # bt709
        times = [float(frame.pts * frame.time_base) for frame in container.decode(video=0)]
    assert times == pytest.approx([pts_of(i) / 1000 for i in range(23)], abs=1e-6)
    assert not job.tmp.exists()


def test_a_head_is_masked_for_three_more_frames_and_nowhere_else(tmp_path, written):
    """框出現在第 5 格：第 5～8 格遮，第 9 格不遮；沒遮的格與原片逐像素相同。"""
    write_video(tmp_path / "a.mkv", frames=14)
    write_heads(tmp_path / "head_boxes.parquet", head_rows(_CAMERA, "a.mkv", 14, {5: [_BOX]}))

    mask_segment(_job(tmp_path))

    original = _decoded(tmp_path / "a.mkv")
    changed = [not np.array_equal(a, b) for a, b in zip(original, written, strict=True)]
    assert [i for i, c in enumerate(changed) if c] == [5, 6, 7, 8]


def test_the_mask_covers_the_enlarged_box(tmp_path, written):
    """框寬 40、放大成 50：原框外 4 個像素處要遮到，再外面不行。"""
    write_video(tmp_path / "a.mkv", frames=1)
    write_heads(tmp_path / "head_boxes.parquet", head_rows(_CAMERA, "a.mkv", 1, {0: [_BOX]}))

    mask_segment(_job(tmp_path))

    changed = (written[0] != _decoded(tmp_path / "a.mkv")[0])[:HEIGHT]
    assert changed[45:55, 36:39].any()
    assert not changed[:, :34].any()
    assert not changed[:, 86:].any()


def test_history_starts_empty_for_each_video(tmp_path, written):
    """前一支最後一格有頭，不能帶到下一支的開頭。"""
    write_video(tmp_path / "a.mkv", frames=4)
    write_video(tmp_path / "b.mkv", frames=4, seed=1)
    write_heads(
        tmp_path / "head_boxes.parquet",
        head_rows(_CAMERA, "a.mkv", 4, {3: [_BOX]}) + head_rows(_CAMERA, "b.mkv", 4),
    )

    mask_segment(_job(tmp_path, "a.mkv"))
    written.clear()
    mask_segment(_job(tmp_path, "b.mkv"))

    assert all(
        np.array_equal(a, b) for a, b in zip(_decoded(tmp_path / "b.mkv"), written, strict=True)
    )


@pytest.mark.parametrize("recorded", [9, 12])
def test_a_frame_count_mismatch_leaves_nothing(tmp_path, recorded):
    write_video(tmp_path / "a.mkv", frames=10)
    write_heads(tmp_path / "head_boxes.parquet", head_rows(_CAMERA, "a.mkv", recorded))

    with pytest.raises(HeadBoxesError):
        mask_segment(_job(tmp_path))

    assert _leftovers(tmp_path) == []


def test_a_size_mismatch_is_rejected(tmp_path):
    write_video(tmp_path / "a.mkv", frames=2)
    rows = [(*row[:-2], 3840, 2160) for row in head_rows(_CAMERA, "a.mkv", 2)]
    write_heads(tmp_path / "head_boxes.parquet", rows)

    with pytest.raises(HeadBoxesError):
        mask_segment(_job(tmp_path))


@pytest.mark.parametrize("replaced", ["head_boxes.parquet", "a.mkv"])
def test_inputs_replaced_midway_leave_nothing(tmp_path, monkeypatch, replaced):
    """途中重跑偵測：留下用舊框遮的影片，下次執行會把它當成已經做好。"""
    write_video(tmp_path / "a.mkv", frames=6)
    write_heads(tmp_path / "head_boxes.parquet", head_rows(_CAMERA, "a.mkv", 6))
    real_load = ms.load_segment_heads

    def _load_then_replace(*args):
        heads = real_load(*args)
        fresh = tmp_path / "fresh"
        fresh.write_bytes((tmp_path / replaced).read_bytes())
        fresh.replace(tmp_path / replaced)
        return heads

    monkeypatch.setattr(ms, "load_segment_heads", _load_then_replace)

    with pytest.raises(ms.InputsReplacedError):
        mask_segment(_job(tmp_path))

    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("stage", ["Mosaic.apply", "MaskedVideoWriter.write"])
def test_an_error_in_any_stage_stops_the_others(tmp_path, monkeypatch, stage):
    """影格數遠多於 queue 上限：出錯的那段不再取件時，前一段要停得下來。"""

    def _boom(*_args):
        raise OSError("人工注入：磁碟滿了")

    write_video(tmp_path / "a.mkv", frames=60)
    write_heads(tmp_path / "head_boxes.parquet", head_rows(_CAMERA, "a.mkv", 60))
    owner, attribute = stage.split(".")
    monkeypatch.setattr(getattr(ms, owner), attribute, _boom)

    with pytest.raises(OSError):
        mask_segment(_job(tmp_path))

    assert _leftovers(tmp_path) == []

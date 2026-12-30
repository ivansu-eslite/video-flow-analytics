"""真的用顯示卡畫馬賽克、讀片與壓縮。

CI 沒有顯示卡，平常不會跑；改到 `mosaic.cu`、`mosaic.py`、`video_io.py`，或升級 CuPy、PyAV、
驅動之後，要在有 NVIDIA 顯示卡的機器上手動跑：

    uv run --directory head_masking pytest -m gpu
"""

import av
import cupy as cp
import numpy as np
import pytest
from conftest import head_rows, pts_of, write_heads, write_video
from software_video import ellipse, paint

from head_masking.services.mask_segment import SegmentJob, mask_segment
from head_masking.services.mosaic import Mosaic, plan_rects
from head_masking.services.video_io import MaskedVideoWriter, SourceVideo, gpu_works

pytestmark = pytest.mark.gpu

# 顯示卡壓不了太小的畫面
SIZE = (640, 368)


@pytest.fixture(scope="module", autouse=True)
def _ffmpeg_opens_the_gpu_first(tmp_path_factory):
    """同一個進程裡 CuPy 先開顯示卡的話，FFmpeg 會開不起來；正式程式一定先開影片。"""
    path = tmp_path_factory.mktemp("gpu") / "first.mkv"
    write_video(path, frames=1, size=SIZE)
    source = SourceVideo(path)
    yield
    source.close()


def _random_boxes(rng, count: int, width: int, height: int) -> np.ndarray:
    """從 1 像素到半個畫面，有些壓在邊上、有些互相重疊。"""
    centre = rng.uniform((-10, -10), (width + 10, height + 10), (count, 2))
    half = np.exp(rng.uniform(0, np.log(height / 4), (count, 2)))
    return np.hstack([centre - half, centre + half]).astype(np.float32)


@pytest.mark.parametrize("seed", range(5))
def test_the_picture_matches_the_definition(seed):
    """跟照定義直接算的結果逐像素相同：橢圓外不變、6×6 塊的平均、小框填灰、重疊由新的決定。"""
    rng = np.random.default_rng(seed)
    width, height = 642, 362
    per_frame = [_random_boxes(rng, n, width, height) for n in (0, 1, 30, 7, 0, 60)]
    rects = plan_rects(per_frame, width, height)
    mosaic = Mosaic(rects, width, height)
    for index in range(1, len(rects)):
        luma = rng.integers(0, 256, (height, width), dtype=np.uint8)
        chroma = rng.integers(0, 256, (height // 2, width // 2, 2), dtype=np.uint8)
        expected = [luma.copy(), chroma[..., 0].copy(), chroma[..., 1].copy()]
        paint(expected, rects[index])

        on_gpu = cp.asarray(luma), cp.asarray(chroma)
        mosaic.apply_planes(index, *on_gpu)

        got_luma, got_chroma = (cp.asnumpy(plane) for plane in on_gpu)
        assert np.array_equal(got_luma, expected[0])
        assert np.array_equal(got_chroma, np.dstack(expected[1:]))
        assert not np.array_equal(got_luma, luma)


def test_a_picture_of_another_shape_is_rejected():
    mosaic = Mosaic(plan_rects([np.array([[10, 10, 50, 50]])], 640, 360), 640, 360)

    with pytest.raises(ValueError):
        mosaic.apply_planes(0, cp.zeros((362, 640), cp.uint8), cp.zeros((181, 320, 2), cp.uint8))
    with pytest.raises(ValueError):
        mosaic.apply_planes(0, cp.zeros((360, 640), cp.uint16), cp.zeros((180, 320, 2), cp.uint16))


def test_a_whole_video(tmp_path, monkeypatch):
    """送進壓縮器的畫面只有第 5～8 格的橢圓內改過；成品的格數、時間、格式都對。"""
    before_encoding = []
    real_write = MaskedVideoWriter.write

    def _recording_write(self, frame):
        before_encoding.append(frame.to_ndarray())
        real_write(self, frame)

    monkeypatch.setattr(MaskedVideoWriter, "write", _recording_write)
    write_video(tmp_path / "a.mkv", frames=40, size=SIZE)
    rows = head_rows("loc_cam001", "a.mkv", 40, {5: [(200, 100, 280, 200)]}, size=SIZE)
    write_heads(tmp_path / "head_boxes.parquet", rows)
    output = tmp_path / "masked" / "a.mkv"

    mask_segment(
        SegmentJob(
            source=tmp_path / "a.mkv",
            output=output,
            tmp=output.with_name("a.mkv.tmp"),
            head_boxes=tmp_path / "head_boxes.parquet",
            camera_id="loc_cam001",
        )
    )

    width, height = SIZE
    # 80×100 放大成 100×125，往外對齊到偶數
    inside = ellipse((190, 86, 290, 214), width, height)
    with av.open(str(tmp_path / "a.mkv")) as container:
        original = [f.to_ndarray(format="nv12") for f in container.decode(video=0)]
    for index, (old, new) in enumerate(zip(original, before_encoding, strict=True)):
        changed = old[:height] != new[:height]
        assert not changed[~inside].any()
        assert (changed[inside].mean() > 0.9) == (index in (5, 6, 7, 8))
        assert changed.any() == (index in (5, 6, 7, 8))
    with av.open(str(output)) as container:
        assert [s.type for s in container.streams] == ["video"]
        context = container.streams.video[0].codec_context
        assert (context.name, context.width, context.height) == ("hevc", *SIZE)
        assert context.colorspace == 1  # bt709
        times = [float(f.pts * f.time_base) for f in container.decode(video=0)]
    assert times == pytest.approx([pts_of(i) / 1000 for i in range(40)], abs=1e-6)


def test_ten_bit_video_is_rejected(tmp_path):
    write_video(tmp_path / "a.mkv", frames=2, size=SIZE, pixel_format="yuv420p10le")
    source = SourceVideo(tmp_path / "a.mkv")

    with pytest.raises(ValueError):
        next(source.frames())
    source.close()


def test_the_probe(tmp_path, monkeypatch):
    write_video(tmp_path / "a.mkv", frames=2, size=SIZE)
    assert gpu_works(tmp_path / "a.mkv")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert not gpu_works(tmp_path / "a.mkv")

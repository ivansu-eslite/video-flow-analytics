"""用 NVIDIA 顯示卡讀片與壓縮，以及開工前確認顯示卡能用。

影格從解碼到壓縮都留在顯示卡上：4K 一格約 12 MB，搬回主記憶體再搬回去，比畫馬賽克本身
還久。
"""

import multiprocessing as mp
from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from av.codec.hwaccel import HWAccel
from av.video.frame import VideoFrame
from vfa_observability import StructuredLogger

from head_masking.services.mosaic import Mosaic

logger = StructuredLogger(component="video_io")

# 不准偷偷退回 CPU 解碼：速度差好幾倍，而且沒有任何訊號。is_hw_owned：影格留在顯示卡上
_HWACCEL = {"device_type": "cuda", "allow_software_fallback": False, "is_hw_owned": True}
# 解出來的影格（放在哪裡、像素怎麼排）；10-bit 等其他排法 mosaic.cu 不會畫
_DECODED_FORMAT = ("cuda", "nv12")
# 同一種影片不靠顯示卡解出來時的像素格式：8-bit 4:2:0，j 是全範圍色彩
_SUPPORTED_SOFTWARE_FORMATS = ("yuv420p", "yuvj420p")
_ENCODER = "hevc_nvenc"
_ENCODER_FORMAT = "cuda"
# p1 是最快的一級。壓縮是最花時間的一段；碼率相同時，畫質比 p4 低約 0.3 dB
_ENCODER_OPTIONS = {"preset": "p1", "rc": "vbr"}
# 輸出先寫成 `.tmp`，容器格式不能靠檔名猜
_CONTAINER_FORMAT = {"mkv": "matroska"}
_BT709 = 1
_LIMITED_RANGE = 1
# 試開顯示卡最多等多久。正常幾秒內就有結果，只防驅動卡死時整批停在這裡；更慢的機器
# 會被誤判成不能用時再放寬
_PROBE_TIMEOUT_SECONDS = 120


class SourceVideo:
    """開啟一支原片並逐格解碼。"""

    def __init__(self, path: Path):
        self._path = path
        self._container = av.open(str(path), hwaccel=HWAccel(**_HWACCEL) if _HWACCEL else None)
        if not self._container.streams.video:
            self._container.close()
            raise ValueError(f"{path} 不含視訊串流。")
        self._stream = self._container.streams.video[0]
        self.width: int = self._stream.codec_context.width
        self.height: int = self._stream.codec_context.height
        self.time_base: Fraction = self._stream.time_base
        self.rate = self._stream.average_rate or self._stream.guessed_rate
        # 串流本身通常沒標碼率，取容器的值（檔案大小除以長度）
        self.bit_rate: int = self._container.bit_rate

    def frames(self) -> Iterator[VideoFrame]:
        """逐格交出畫面，可以就地改。

        顯示卡解出來的影格是解碼器另外複製的一份，不是它拿來解後面幾格的參考影格，改了
        不會影響後面。

        Raises:
            ValueError: 像素格式或尺寸不對或中途改變、影格沒有時間戳。
        """
        for index, frame in enumerate(self._container.decode(self._stream)):
            found = (frame.format.name, frame.sw_format and frame.sw_format.name)
            if found != _DECODED_FORMAT:
                raise ValueError(
                    f"{self._path} 第 {index} 格的像素格式是 {found}，只處理 {_DECODED_FORMAT}。"
                )
            if (frame.width, frame.height) != (self.width, self.height):
                raise ValueError(f"{self._path} 第 {index} 格的畫面尺寸中途改變。")
            if frame.pts is None:
                raise ValueError(f"{self._path} 第 {index} 格沒有時間戳。")
            yield frame

    def close(self) -> None:
        self._container.close()


class MaskedVideoWriter:
    """把遮好的影格壓成 H.265，時間戳與碼率比照原片；不寫入聲音。"""

    def __init__(self, path: Path, container_ext: str, source: SourceVideo):
        if not source.bit_rate:
            raise ValueError("讀不到原片的碼率，無法決定輸出要壓到多大。")
        if not source.rate:
            raise ValueError("讀不到原片的每秒格數。")
        self._container = av.open(
            str(path), "w", format=_CONTAINER_FORMAT.get(container_ext, container_ext)
        )
        self._stream = self._container.add_stream(_ENCODER, rate=source.rate)
        _configure_encoder(self._stream.codec_context, source)
        self._stream.time_base = source.time_base
        self._stream.bit_rate = source.bit_rate

    def write(self, frame: VideoFrame) -> None:
        self._container.mux(self._stream.encode(_without_type(frame)))

    def close(self) -> None:
        """送出編碼器裡剩下的影格並收尾。"""
        self._container.mux(self._stream.encode(None))
        self._container.close()

    def abort(self) -> None:
        """不送剩下的影格，只關檔；檔案由呼叫端刪。"""
        self._container.close()


def _configure_encoder(context, source: SourceVideo) -> None:
    context.width = source.width
    context.height = source.height
    context.pix_fmt = _ENCODER_FORMAT
    context.time_base = source.time_base
    context.options = dict(_ENCODER_OPTIONS)
    # 有 B 影格時第一格的解碼時間是負的，容器會把整支影片的時間往後平移
    context.max_b_frames = 0
    # 攝影機把色彩標籤寫成 gbr，播放器照著解會整片變色；像素值本身是 bt709，只改標籤
    context.color_primaries = _BT709
    context.color_trc = _BT709
    context.colorspace = _BT709
    context.color_range = _LIMITED_RANGE


def _without_type(frame: VideoFrame) -> VideoFrame:
    """清掉影格在原片裡的類型（I／P）；留著的話，編碼器會被迫照原片的位置壓。"""
    frame.pict_type = 0
    return frame


def _probe_gpu(path: Path) -> None:
    """用顯示卡解一格、畫一個馬賽克、壓一格；任何一步不行就記下原因、以非 0 結束。"""
    try:
        source = SourceVideo(path)
        try:
            frame = next(source.frames())
            whole = np.array([[0, 0, source.width, source.height]])
            Mosaic([whole], source.width, source.height).apply(0, frame)
            encoder = av.CodecContext.create(_ENCODER, "w")
            _configure_encoder(encoder, source)
            encoder.framerate = source.rate
            encoder.encode(_without_type(frame))
            encoder.encode(None)
        finally:
            source.close()
    except Exception as exc:
        logger.error("試用顯示卡失敗", path=str(path), error=f"{type(exc).__name__}: {exc}")
        raise SystemExit(1) from None


def gpu_works(path: Path) -> bool:
    """在另一個進程試，主進程才不會整天佔著一塊顯示卡記憶體。"""
    process = mp.get_context("spawn").Process(target=_probe_gpu, args=(path,), daemon=True)
    process.start()
    process.join(_PROBE_TIMEOUT_SECONDS)
    if process.is_alive():
        logger.error("試用顯示卡逾時", seconds=_PROBE_TIMEOUT_SECONDS)
        process.kill()
        process.join()
    return process.exitcode == 0


def _usable_as_sample(path: Path) -> bool:
    """不靠顯示卡也解得出第一格，而且是這裡處理得了的像素格式。"""
    try:
        with av.open(str(path)) as container:
            frame = next(container.decode(video=0), None) if container.streams.video else None
            if frame is not None and frame.format.name in _SUPPORTED_SOFTWARE_FORMATS:
                return True
            reason = "沒有畫面" if frame is None else f"不支援的像素格式 {frame.format.name}"
    except av.FFmpegError as exc:
        reason = f"{type(exc).__name__}: {exc}"
    logger.warning("這支影片不能拿來試顯示卡", path=str(path), error=reason)
    return False


def require_gpu(samples: list[Path], probe: Callable[[Path], bool] = gpu_works) -> None:
    """開工前確認顯示卡能讀片、畫馬賽克、壓縮。

    拿來試的是第一支**本身沒問題**的影片：直接拿第一支的話，它剛好是壞檔或不支援的格式時，
    會被誤認成顯示卡不能用，整天都做不了。

    Args:
        samples: 今天要處理的影片。
        probe: 試顯示卡的函式，測試時替換。

    Raises:
        RuntimeError: 顯示卡不能用。
    """
    sample = next((path for path in samples if _usable_as_sample(path)), None)
    if sample is None:
        # 問題在影片、不在顯示卡；往下走，每一支各自回報失敗
        logger.error("沒有任何一支影片能拿來試顯示卡")
    elif not probe(sample):
        raise RuntimeError(
            "顯示卡不能用（原因見上方訊息），這一天沒有開始遮蔽。head_masking 只支援"
            " NVIDIA 顯示卡，沒有 CPU 版。"
        )

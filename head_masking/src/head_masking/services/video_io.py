"""讀片與壓縮：NVIDIA 顯示卡與 CPU 兩條路，以及開工時選哪一條。

兩條路交出來的都是主記憶體裡的 numpy 影格，馬賽克因此只需要一份程式。
"""

import multiprocessing as mp
from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path
from typing import Literal, NamedTuple

import av
import numpy as np
from av.codec.hwaccel import HWAccel
from vfa_observability import StructuredLogger

logger = StructuredLogger(component="video_io")

Device = Literal["gpu", "cpu"]

# 顯示卡解出來的是 nv12，CPU 解出來的是 yuv420p；編碼器吃同一種，不必再轉換。
PIXEL_FORMAT: dict[str, str] = {"gpu": "nv12", "cpu": "yuv420p"}
_ENCODER = {"gpu": "hevc_nvenc", "cpu": "libx265"}
_ENCODER_OPTIONS = {
    "gpu": {"preset": "p4", "rc": "vbr"},
    # CPU 上壓縮是最慢的一段，用最快的預設。frame-threads=1（一次只壓一格）不能拿掉：
    # 預設的多格並行在小畫面上會偶發卡死或當掉（卡在 libx265 內部），卡死時沒有任何
    # 訊息；改成 1 之後實測速度差不多，因為同一格內仍會用到所有核心
    "cpu": {"preset": "ultrafast", "x265-params": "log-level=error:frame-threads=1"},
}
# 輸出先寫成 `.tmp`，容器格式不能靠檔名猜
_CONTAINER_FORMAT = {"mkv": "matroska"}
_BT709 = 1
_LIMITED_RANGE = 1
# 試開顯示卡最多等多久。正常幾秒內就有結果，只防驅動卡死時整批停在這裡；更慢的機器
# 會被誤判成不能用時再放寬
_PROBE_TIMEOUT_SECONDS = 120


class Frame(NamedTuple):
    """一格畫面：`image` 是 `(h*3/2, w)` 的 YUV 陣列，`pts` 沿用原片。"""

    image: np.ndarray
    pts: int


class SourceVideo:
    """開啟一支原片並逐格解碼。"""

    def __init__(self, path: Path, device: Device):
        self._path = path
        self._device = device
        # 指定顯示卡就不准偷偷退回 CPU：速度會差好幾倍，而且沒有任何訊號
        hwaccel = HWAccel("cuda", allow_software_fallback=False) if device == "gpu" else None
        self._container = av.open(str(path), hwaccel=hwaccel)
        if not self._container.streams.video:
            self._container.close()
            raise ValueError(f"{path} 不含視訊串流。")
        self._stream = self._container.streams.video[0]
        if device == "cpu":
            self._stream.thread_type = "AUTO"
        self.width: int = self._stream.codec_context.width
        self.height: int = self._stream.codec_context.height
        self.time_base: Fraction = self._stream.time_base
        self.rate = self._stream.average_rate or self._stream.guessed_rate
        # 串流本身通常沒標碼率，取容器的值（檔案大小除以長度）
        self.bit_rate: int = self._container.bit_rate

    def frames(self) -> Iterator[Frame]:
        """逐格交出畫面的複本。

        一定要是複本：CPU 解出來的影格同時是解碼器的參考影格，就地改會讓後面的格帶著
        馬賽克的殘影。`to_ndarray()` 會複製。

        Raises:
            ValueError: 像素格式或尺寸中途改變、影格沒有時間戳。
        """
        expected = PIXEL_FORMAT[self._device]
        for index, frame in enumerate(self._container.decode(self._stream)):
            if frame.format.name != expected:
                raise ValueError(
                    f"{self._path} 第 {index} 格的像素格式是 {frame.format.name}，"
                    f"只處理 {expected}。"
                )
            if (frame.width, frame.height) != (self.width, self.height):
                raise ValueError(f"{self._path} 第 {index} 格的畫面尺寸中途改變。")
            if frame.pts is None:
                raise ValueError(f"{self._path} 第 {index} 格沒有時間戳。")
            yield Frame(frame.to_ndarray(), frame.pts)

    def close(self) -> None:
        self._container.close()


class MaskedVideoWriter:
    """把遮好的影格壓成 H.265，時間戳與碼率比照原片；不寫入聲音。"""

    def __init__(self, path: Path, container_ext: str, source: SourceVideo, device: Device):
        if not source.bit_rate:
            raise ValueError("讀不到原片的碼率，無法決定輸出要壓到多大。")
        if not source.rate:
            raise ValueError("讀不到原片的每秒格數。")
        self._pixel_format = PIXEL_FORMAT[device]
        self._time_base = source.time_base
        self._container = av.open(
            str(path), "w", format=_CONTAINER_FORMAT.get(container_ext, container_ext)
        )
        self._stream = self._container.add_stream(_ENCODER[device], rate=source.rate)
        _configure_encoder(
            self._stream.codec_context, source.width, source.height, source.time_base, device
        )
        self._stream.time_base = source.time_base
        self._stream.bit_rate = source.bit_rate

    def write(self, frame: Frame) -> None:
        image = av.VideoFrame.from_ndarray(frame.image, format=self._pixel_format)
        image.pts = frame.pts
        image.time_base = self._time_base
        self._container.mux(self._stream.encode(image))

    def close(self) -> None:
        """送出編碼器裡剩下的影格並收尾。"""
        self._container.mux(self._stream.encode(None))
        self._container.close()

    def abort(self) -> None:
        """不送剩下的影格，只關檔；檔案由呼叫端刪。"""
        self._container.close()


def _configure_encoder(context, width: int, height: int, time_base, device: Device) -> None:
    context.width = width
    context.height = height
    context.pix_fmt = PIXEL_FORMAT[device]
    context.time_base = time_base
    context.options = dict(_ENCODER_OPTIONS[device])
    # 有 B 影格時第一格的解碼時間是負的，容器會把整支影片的時間往後平移
    context.max_b_frames = 0
    # 攝影機把色彩標籤寫成 gbr，播放器照著解會整片變色；像素值本身是 bt709，只改標籤
    context.color_primaries = _BT709
    context.color_trc = _BT709
    context.colorspace = _BT709
    context.color_range = _LIMITED_RANGE


def _probe_gpu(path: Path) -> None:
    """用顯示卡解一格、壓一格；任何一步不行就拋錯。"""
    source = SourceVideo(path, "gpu")
    try:
        first = next(source.frames())
        encoder = av.CodecContext.create(_ENCODER["gpu"], "w")
        _configure_encoder(encoder, source.width, source.height, source.time_base, "gpu")
        encoder.framerate = source.rate
        image = av.VideoFrame.from_ndarray(first.image, format=PIXEL_FORMAT["gpu"])
        image.pts, image.time_base = first.pts, source.time_base
        encoder.encode(image)
        encoder.encode(None)
    finally:
        source.close()


def gpu_works(path: Path) -> bool:
    """在另一個進程試，主進程才不會整天佔著一塊顯示卡記憶體。"""
    process = mp.get_context("spawn").Process(target=_probe_gpu, args=(path,), daemon=True)
    process.start()
    process.join(_PROBE_TIMEOUT_SECONDS)
    if process.is_alive():
        logger.warning("試用顯示卡逾時", seconds=_PROBE_TIMEOUT_SECONDS)
        process.kill()
        process.join()
    return process.exitcode == 0


def _readable(path: Path) -> bool:
    """用 CPU 解得出第一格。"""
    try:
        source = SourceVideo(path, "cpu")
        try:
            return next(source.frames(), None) is not None
        finally:
            source.close()
    except (av.FFmpegError, RuntimeError, ValueError) as exc:
        logger.warning("影片讀不出來", path=str(path), error=f"{type(exc).__name__}: {exc}")
        return False


def choose_device(
    setting: str, samples: list[Path], probe: Callable[[Path], bool] = gpu_works
) -> Device:
    """決定整批用顯示卡還是 CPU，之後不再改。

    拿來試的是第一支**用 CPU 讀得出來**的影片：直接拿第一支的話，它剛好是壞檔時會被
    誤認成顯示卡不能用，整天改用慢好幾倍的 CPU。

    Args:
        setting: `[mask].device`。
        samples: 今天要處理的影片。
        probe: 試顯示卡的函式，測試時替換。

    Raises:
        RuntimeError: 指定 `"gpu"` 卻開不起來。
    """
    if setting == "cpu":
        return "cpu"
    sample = next((path for path in samples if _readable(path)), None)
    if sample is None:
        # 問題在影片、不在顯示卡；照設定往下走，每一支各自回報失敗
        logger.error("沒有任何一支影片讀得出來，無法試用顯示卡")
        return "gpu" if setting == "gpu" else "cpu"
    if probe(sample):
        return "gpu"
    if setting == "gpu":
        raise RuntimeError(
            "[mask].device 指定要用顯示卡，但讀片或壓縮開不起來（原因見上方訊息）。"
            "要改用 CPU 請把 device 設成 \"cpu\" 或 \"auto\"。"
        )
    logger.warning("顯示卡不能用，這一批改用 CPU，速度會慢很多")
    return "cpu"

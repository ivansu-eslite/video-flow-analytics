"""把當天影片裡的人頭打上馬賽克的 CLI 進入點（`head_masking`）。

從 `config.toml` 取參數後呼叫 `mask_daily`。要先跑過同一天的 `video_analyze`。
"""

import sys

from head_masking.models.config import settings
from head_masking.services.mask_daily import mask_daily


def main() -> None:
    """有任何一支影片沒做出來，結束碼就是 1。

    Raises:
        ValueError: `config.toml` 的 `[input].date` 未設定。
    """
    if settings.input.date is None:
        raise ValueError("config.toml 的 [input].date 未設定，請指定要遮蔽的日期。")
    result = mask_daily(
        date=settings.input.date,
        bucket_dir=settings.input.bucket_dir,
        camera_ids=settings.input.camera_ids,
        device=settings.mask.device,
        workers=settings.mask.workers,
    )
    if result.failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

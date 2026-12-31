"""列出某攝影機某一天的影片片段。

資料夾規則與 video_analyze 讀片時相同：`{bucket}/{攝影機}/{YYYY}/{MM}/{DD}/*.{副檔名}`。
套件之間不互相 import，所以這裡自己列一次；兩邊若對不上，會以「人頭框裡沒有這支影片」
報錯，不會靜默漏遮。
"""

import datetime
from pathlib import Path


def list_segments(
    bucket_dir: Path, stream_dirname: str, day: datetime.date, file_ext: str
) -> list[Path]:
    """依檔名（也就是錄影時間）排序；當天沒有資料夾時回空清單。"""
    day_dir = bucket_dir / stream_dirname / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}"
    return sorted(day_dir.glob(f"*.{file_ext}"))

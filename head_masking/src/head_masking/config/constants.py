"""輸出位置、人頭框檔的欄位與遮法。

遮法的四個數值刻意是常數而不是設定：遮得夠不夠是這個套件存在的理由，不該因為某台
機器的設定檔不同而不同（見 ADR-019）。改了任何一個，都要先清掉已經產出的 `masked/`，
否則同一天會混著兩種遮法。
"""

from pathlib import Path

# 輸出根目錄（cwd 相對），底下再掛 bucket 名稱與日期，與其他套件同一棵樹。
OUTPUT_ROOT = Path("outputs")

# video_analyze 產出的人頭框檔名。
HEAD_BOXES_FILENAME = "head_boxes.parquet"
# 該檔必須具備的欄位；video_analyze 的 HEAD_BOXES_SCHEMA 改欄位時這裡要一起改。
HEAD_BOXES_COLUMNS = (
    "camera_id",
    "segment",
    "frame_id",
    "x1",
    "y1",
    "x2",
    "y2",
    "frame_width",
    "frame_height",
)

# 遮好的影片放在 `<日期>/masked/<攝影機>/<原片檔名>`。
MASKED_DIRNAME = "masked"
LOCK_FILENAME = ".lock"
TMP_SUFFIX = ".tmp"

# --- 遮法 ---
# 每顆頭切成幾乘幾個色塊。
MOSAIC_GRID = 6
# 偵測框的寬和高各放大成幾倍，中心不變。
BOX_SCALE = 1.25
# 除了當格，再往前補幾格的框：偵測偶爾漏掉一兩格時，頭不會閃出來。
HISTORY_FRAMES = 3
# 框的任一邊不超過這個像素數時改填灰：6 像素切成 6 格，一格最多一個像素，等於沒遮。
MAX_GRAY_SIDE = 6
GRAY = 128

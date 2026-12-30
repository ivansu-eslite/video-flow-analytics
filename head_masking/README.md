# head_masking

把一天錄影裡的人頭打上馬賽克，讓離開機房主機的只有遮過的影片。

人頭的位置直接用 `video_analyze` 偵測時存下的 `head_boxes.parquet`，不會再偵測一次，所以
遮到的頭跟人流統計看到的是同一批。

> **輸出不等於「已完全去識別化」。** 偵測沒找到的頭遮不到：先前在 270 張測試畫面上，熟人
> 認得出的頭約有 17% 沒遮到。連續漏偵測超過 3 格，頭也會露出來。

## 安裝與執行

**只支援 NVIDIA 顯示卡**，驅動要 580 版以上，沒有 CPU 版。開工前會先拿一支影片試一次；
顯示卡不能用就報錯停下、結束碼 1，不會產出任何影片。

先對同一天跑過 `video_analyze`，再執行：

```bash
# 在 repo 根目錄執行
uv sync --package head_masking   # 不含 torch；CuPy 約 440 MB
uv run --package head_masking head_masking
```

跑完會印一行 `遮蔽結束`，列出做好（`done`）、跳過（`skipped`）與失敗（`failed`）各幾支。
有任何一支失敗，結束碼就是 1，並另外列出是哪幾支。

以前分析過的日期若沒有 `head_boxes.parquet`，要先重跑一次 `video_analyze`。

## 設定

`config.toml`，也可以用環境變數覆寫（例如 `MASK__WORKERS=2`）：

| 區塊 | 欄位 | 預設 | 說明 |
| --- | --- | --- | --- |
| `[input]` | `bucket_dir` | `bucket_name1` | 原片所在的 bucket 根目錄 |
| | `date` | 必填 | 要遮蔽的日期 |
| | `camera_ids` | `[]` | 要處理的攝影機，空清單代表全部 |
| `[mask]` | `workers` | `4` | 同時處理幾支影片 |

量過 1～6 支：4 支以上不會再快多少，4 支約用掉 3.5 GB 顯示卡記憶體。

## 輸出

```
outputs/<bucket>/<日期>/
  head_boxes.parquet                     # 輸入，video_analyze 產出
  masked/<攝影機>/<原片檔名>              # 遮好的影片
```

- H.265，解析度、格數與每一格的時間跟原片相同，碼率跟原片相近。檔案大小跟原片差不多，
  磁碟要預留約一倍的空間。
- **沒有聲音**：原片可能錄到談話，只遮畫面聲音照樣洩漏。

重跑同一天時，已經做好的會跳過；人頭框或原片比輸出新，就重做那一支。
**改了程式裡的遮法之後，要先刪掉 `masked/` 再重跑**，否則舊的影片會被當成做好了。

## 遮法

- 每顆頭蓋一個橢圓，裡面切成 6×6 個色塊。
- 橢圓的範圍是偵測框的寬和高各放大成 1.25 倍、中心不變。
- 每一格都把「這一格＋前 3 格」的框一起遮，偵測偶爾漏一兩格時頭不會閃出來。
- 放大後任一邊仍不超過 6 像素的框改填灰色，那麼小的框切成 6×6 等於沒遮。

這些數值寫在 `config/constants.py`，刻意不做成設定。理由與其他取捨見
[ADR-019](../docs/adr/shared/019-head-boxes-and-masking.md)。

## 什麼時候不會產出影片

寧可不出片，也不出沒遮好的片。遇到下列情況，那一支不產出、上次留下的也會刪掉，其他支
照做：

- `head_boxes.parquet` 裡沒有這支影片，或它的格數不連續。
- 人頭框的格數或畫面尺寸跟影片對不上。
- 影片讀不出來、讀不到碼率、不是 8-bit 4:2:0，或中途出錯。
- 遮到一半時人頭框或原片被換掉（例如同時重跑了 `video_analyze`）。

這擋的是資料不齊，擋不了偵測漏掉的頭。

## 已知限制

- 壓縮程式或顯示卡驅動若整個卡死，那一支會一直等，不會自己報錯。log 很久沒有新的一行時，
  按 Ctrl+C 中止再重跑，做好的會跳過。
- 主進程被 `kill -9` 強制結束時，手上那幾支的子進程會繼續跑完才停，這段時間仍佔著顯示卡。
  一般的 `kill` 與 Ctrl+C 會連子進程一起停。

## 速度

在 RTX 5090、20 執行緒的主機上，同一批 9 支約 5 分鐘的影片（3 支 4K、6 支 1080p）各跑三次，
當時主機上還有別的工作在跑：

| | 三次的總時間 |
| --- | --- |
| 遮蔽（`head_masking`，同時 4 支） | 32.9、36.3、34.2 秒 |
| 偵測加追蹤（`video_analyze`） | 86.3、95.6、98.4 秒 |

照這個速度換算，一整天 1,404 支、4K 佔三分之一時約 1.5 小時；沒有實際跑過一整天。

沒量過的：16 GB 的 RTX 4080、與 `video_analyze` 同時跑。兩者都會比上表慢，換一台主機要重新量。

## 架構

| 模組 | 職責 |
| --- | --- |
| `main.py` | 讀設定、呼叫 `mask_daily`、決定結束碼 |
| `config/constants.py` | 遮法的數值、檔名與 `head_boxes.parquet` 的必要欄位 |
| `models/config.py` | `[input]` 與 `[mask]` 設定 |
| `services/mask_daily.py` | 列出一天的影片、跳過做好的、一支影片開一個進程，大檔先做 |
| `services/mask_segment.py` | 遮一支影片：解碼、畫馬賽克、壓縮三條執行緒 |
| `services/mosaic.py` | 算出每一格要遮哪些位置，叫顯示卡畫 |
| `services/mosaic.cu` | 在顯示卡上畫橢圓馬賽克的 CUDA 程式 |
| `services/video_io.py` | 用顯示卡讀片與壓縮，開工前試顯示卡能不能用 |
| `services/head_boxes.py` | 讀一支影片的人頭框並檢查齊不齊 |
| `services/segments.py` | 依 bucket 的資料夾規則列出影片 |

一支影片的畫面從解碼到壓縮都留在顯示卡上，不搬回主記憶體。

## 開發

```bash
uv run --directory head_masking ruff check .
uv run --directory head_masking pytest          # 用合成的小影片，不需要顯示卡
uv run --directory head_masking pytest -m gpu   # 要有 NVIDIA 顯示卡，幾秒鐘
```

CI 沒有顯示卡，只跑前兩行：讀片、畫馬賽克、壓縮換成 CPU 的替身，測的是要遮哪些位置、資料
核對、換檔、中止與排程。**改到 `mosaic.cu`、`mosaic.py`、`video_io.py`，或升級 CuPy、PyAV、
驅動之後，要在有顯示卡的機器上手動跑第三行**，它會逐像素核對畫出來的馬賽克，並完整遮一支
合成影片。

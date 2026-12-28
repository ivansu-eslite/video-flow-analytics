from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)
from vfa_config import InputConfig, get_toml_path
from vfa_observability import StructuredLogger

logger = StructuredLogger(component="config")


class MaskConfig(BaseModel):
    """遮蔽的執行方式。遮法本身不在這裡，見 `config/constants.py`。

    Attributes:
        device: 讀片與壓縮用什麼跑。`"auto"` 開工時試一次顯示卡、不能用就整批改用
            CPU；`"gpu"` 開不起來就報錯；`"cpu"` 不碰顯示卡。
        workers: 同時處理幾支影片。
    """

    model_config = ConfigDict(extra="forbid")

    device: Literal["auto", "gpu", "cpu"] = "auto"
    workers: int = Field(default=2, ge=1)


class AppConfig(BaseSettings):
    """`config.toml` 與環境變數對應的完整設定，模組載入時組成全域單例 `settings`。

    Attributes:
        input: 共用的 `[input]` 輸入參數（本包讀 `bucket_dir`／`date`／`camera_ids`）。
        mask: 遮蔽的執行方式。
    """

    # extra="forbid" 是 BaseSettings 的預設值，這裡明寫出來讓行為可見：`config.toml`
    # 出現未知的頂層區塊會直接報錯（拼錯的區塊名不會被靜默忽略）。
    model_config = SettingsConfigDict(
        toml_file=get_toml_path(__file__),
        env_nested_delimiter="__",
        extra="forbid",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            TomlConfigSettingsSource(settings_cls),
        )

    input: InputConfig = Field(default_factory=InputConfig)
    mask: MaskConfig = Field(default_factory=MaskConfig)


def load_config() -> AppConfig:
    """載入 `config.toml`（並支援環境變數覆寫）組成 `AppConfig`。

    找不到設定檔時記錄警告並以預設參數啟動；設定檔存在但內容不合法時直接拋出
    `ValidationError`，不吞掉錯誤。

    Returns:
        解析後的 `AppConfig`；找不到 `config.toml` 時為預設值版本。

    Raises:
        ValidationError: `config.toml` 或環境變數提供的值不合法。
    """
    toml_path = get_toml_path(__file__)
    if toml_path is None or not Path(toml_path).exists():
        logger.warning("找不到 config.toml，將使用預設參數啟動", path=toml_path)
    return AppConfig()


# 模組載入時建立全域單例，其他模組直接 import 使用（而非依賴注入）
settings = load_config()

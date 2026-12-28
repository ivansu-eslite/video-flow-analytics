"""設定的區塊、合法值，以及 `main` 的結束碼。"""

import tomllib
from pathlib import Path

import pytest
import vfa_config
from pydantic import ValidationError

from head_masking import main as main_module
from head_masking.models.config import AppConfig, MaskConfig
from head_masking.services.mask_daily import MaskResult


def test_config_sections_match_shared_contract():
    """區塊名等於一段全域的環境變數命名空間，新增前要確認別的套件沒用過（ADR-008）。"""
    assert set(AppConfig.model_fields) == {"input", "mask"}
    assert AppConfig.model_fields["input"].annotation is vfa_config.InputConfig


def test_shipped_config_matches_the_defaults():
    toml = tomllib.loads(
        (Path(__file__).parent.parent / "config.toml").read_text(encoding="utf-8")
    )
    assert MaskConfig(**toml["mask"]) == MaskConfig()


@pytest.mark.parametrize("bad", [{"device": "cuda"}, {"workers": 0}, {"grid": 6}])
def test_invalid_values_are_rejected(bad):
    with pytest.raises(ValidationError):
        MaskConfig(**bad)


def test_environment_variables_override_the_file(monkeypatch):
    monkeypatch.setenv("MASK__DEVICE", "cpu")
    monkeypatch.setenv("INPUT__CAMERA_IDS", '["cam001"]')

    config = AppConfig()

    assert config.mask.device == "cpu"
    assert config.input.camera_ids == ["cam001"]


@pytest.mark.parametrize("failed", [False, True])
def test_exit_code_reports_failures(monkeypatch, failed):
    result = MaskResult(failed=[Path("a.mkv")] if failed else [])
    monkeypatch.setattr(main_module, "mask_daily", lambda **_: result)

    if failed:
        with pytest.raises(SystemExit) as excinfo:
            main_module.main()
        assert excinfo.value.code == 1
    else:
        main_module.main()

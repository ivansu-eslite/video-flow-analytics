#!/usr/bin/env python3
"""一次跑完這個 repo 不連網的測試：根層 tests/ 加上每個 workspace 成員，跟 CI 跑的同一批。

不帶環境變數就全部跑，有紅的結束碼是 1。這裡把顯卡藏起來，要顯卡的測試會跳過（CI 上也是）；
要連那幾支一起跑，用 `uv run --directory video_analyze pytest`。

給自動化工具用的三個環境變數，都可以不設：
FOREMAN_REPORT  把結果寫成 JSON 放到這個檔：共幾個、紅的與跳過的測試名。
FOREMAN_CHECKS  只跑這幾組，空白隔開。組名是最上層資料夾名，底線換成 -：tests、zone-mapping、libs…
FOREMAN_ONLY    一個檔，一行一個測試名（照 JSON 裡的寫法）：重跑它們所在的資料夾，只回報這幾個。
"""

import json
import os
import subprocess
import sys
import tempfile
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UNFINISHED = "這個資料夾的測試沒有跑完"


def folders() -> dict[str, list[str]]:
    """{資料夾: 接在 uv run 後面的參數}。

    成員從根 pyproject.toml 讀，新增成員不必改這裡。CI 漏列成員、或有套件被拿出成員清單，
    tests/test_docs_contract.py 都會紅。
    """
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    members = sorted(
        path.parent.relative_to(ROOT).as_posix()
        for pattern in config["tool"]["uv"]["workspace"]["members"]
        for path in ROOT.glob(f"{pattern}/pyproject.toml")
    )
    return {
        "tests": ["--only-group", "docs-contract", "pytest", "tests/"],
        **{member: ["--directory", member, "pytest"] for member in members},
    }


def group_of(folder: str) -> str:
    return folder.split("/")[0].replace("_", "-")


def run(folder: str, args: list[str], junit: Path) -> dict[str, str]:
    """跑一個資料夾，回 {測試名: ok／red／skipped}；沒跑完時多一個紅的，不會悄悄少算。"""
    command = ["uv", "run", "--locked", *args, "-q", f"--junitxml={junit}"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    code = subprocess.run(command, cwd=ROOT, env=env, check=False).returncode
    try:
        cases = list(ET.parse(junit).iter("testcase"))
    except (OSError, ET.ParseError):
        cases = []
    states: dict[str, str] = {}
    for case in cases:
        # 一行一個名字傳來傳去，名字裡的換行要先去掉
        name = " ".join(f"{folder} {case.get('classname')}::{case.get('name')}".split())
        kinds = {child.tag for child in case}
        state = "red" if kinds & {"failure", "error"} else "skipped" if "skipped" in kinds else "ok"
        if states.get(name) != "red":  # 本體過了、收尾出錯時，同一支會出現兩次
            states[name] = state
    # pytest 的結束碼：0 全過、1 有測試紅，其他都是中途停掉或沒跑起來
    if not cases or code not in (0, 1) or (code == 1 and "red" not in states.values()):
        print(f"{folder}：{UNFINISHED}（結束碼 {code}）", flush=True)
        states[f"{folder} {UNFINISHED}"] = "red"
    return states


def state_after_rerun(name: str, states: dict[str, str]) -> str:
    """點名重跑的這一個現在算什麼。這次沒看到它就算紅，「沒跑到」不能變成「過了」。"""
    folder, _, rest = name.partition(" ")
    # 那個資料夾這次沒跑完：點名的這支就算先過了，也不能算過
    if f"{folder} {UNFINISHED}" in states:
        return "red"
    if name in states:
        return states[name]
    same_folder = [state for other, state in states.items() if other.startswith(f"{folder} ")]
    # 「沒有跑完」與讀不進來的測試檔（pytest 給的名字以 :: 開頭），修好後名字不會再出現：
    # 整個資料夾這次都沒紅才算過
    whole_folder = rest == UNFINISHED or rest.startswith("::")
    if whole_folder and same_folder and "red" not in same_folder:
        return "ok"
    return "red"


def main() -> None:
    todo = folders()
    groups = list(dict.fromkeys(group_of(folder) for folder in todo))
    wanted = os.environ.get("FOREMAN_CHECKS", "").split() or groups
    if unknown := [group for group in wanted if group not in groups]:
        sys.exit(f"不認得的組：{'、'.join(unknown)}（有 {'、'.join(groups)}）")
    todo = {folder: args for folder, args in todo.items() if group_of(folder) in wanted}

    only = None
    if only_file := os.environ.get("FOREMAN_ONLY"):
        only = [n for n in Path(only_file).read_text(encoding="utf-8").splitlines() if n.strip()]
        named = {name.partition(" ")[0] for name in only}
        todo = {folder: args for folder, args in todo.items() if folder in named}

    states: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for i, (folder, args) in enumerate(todo.items()):
            print(f"== {folder}", flush=True)
            states |= run(folder, args, Path(tmp) / f"{i}.xml")
    if only is not None:
        states = {name: state_after_rerun(name, states) for name in only}

    red = [name for name, state in states.items() if state == "red"]
    skipped = [name for name, state in states.items() if state == "skipped"]
    if report := os.environ.get("FOREMAN_REPORT"):
        body = {"format": 1, "total": len(states), "red": red, "skipped": skipped}
        Path(report).write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    for label, names in (("跳過", skipped), ("紅", red)):
        for name in names:
            print(f"{label}：{name}")
    print(f"共 {len(states)} 個，紅 {len(red)} 個，跳過 {len(skipped)} 個")
    sys.exit(1 if red else 0)


if __name__ == "__main__":
    main()

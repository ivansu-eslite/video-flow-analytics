"""PR 的測試名單跟它合上去的那顆 main 比：少了測試、或有測試改成跳過，就讓 CI 紅。

由 ci.yml 的 `test-inventory` 關執行，只用標準函式庫（那一關不裝任何相依）。兩個子指令：

- `build`：把各測試關上傳的 junit 報告整理成一份名單 `inventory.json`。
- `compare`：到 GitHub 找那顆 main 的名單，跟這一輪的比，寫摘要並用結束碼決定紅綠。

名單格式：`{"schema": 1, "sha": ..., "groups": {組名: {"tests": [...], "skipped": [...]}}}`，
`skipped` 是 `tests` 的子集。一支測試記成 junit 的 `classname::name`，組名就是報告的檔名。
pytest 把 xfail 也寫成 skipped，所以「改成 xfail」同樣算新跳過。

呼叫 GitHub 失敗時分三類（`ApiError.kind`），判準是「重打一次結果會不會不一樣」：
- 5xx、429、連不上：會，隔 10 秒再試，最多重試 3 次；用完讓這一關紅。不當成「找不到基準」，
  那樣會放行，檢查就悄悄失效了。
- 404、410（附件過期）：找名單時代表沒有基準，只警告、不擋。
- 其餘（401、403、422…）：權杖或權限設錯，重打也一樣，不重試，直接紅。

等 main 那輪最多等 20 分：它最慢的一關 timeout 就是 20 分。
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

SCHEMA = 1
WORKFLOW_FILE = "ci.yml"
INVENTORY_ARTIFACT = "test-inventory"
INVENTORY_FILE = "inventory.json"
ALLOW_LABEL = "allow-test-removal"
CHECK_NAME = "測試一支不能少"

RETRIES = 3
RETRY_SECONDS = 10
POLL_SECONDS = 30
WAIT_SECONDS = 20 * 60

HTTP_STATUS_RE = re.compile(r"\bHTTP (\d{3})\b")


# ---------------------------------------------------------------- 整理名單


def parse_junit(xml: str | bytes) -> dict[str, list[str]]:
    """一份 junit 報告 → `{"tests": [...], "skipped": [...]}`，都排序去重。"""
    tests: set[str] = set()
    skipped: set[str] = set()
    for case in ElementTree.fromstring(xml).iter("testcase"):
        classname = case.get("classname", "")
        if not classname and case.find("error") is not None:
            continue  # 測試檔載入失敗時 pytest 補的一筆，不是測試；那一關本身會紅
        test_id = f"{classname}::{case.get('name', '')}"
        tests.add(test_id)
        if case.find("skipped") is not None:
            skipped.add(test_id)
    return {"tests": sorted(tests), "skipped": sorted(skipped)}


def build_inventory(junit_dir: Path, sha: str) -> dict:
    groups = {p.stem: parse_junit(p.read_bytes()) for p in sorted(junit_dir.glob("*.xml"))}
    if not any(g["tests"] for g in groups.values()):
        raise SystemExit(f"{junit_dir} 裡一支測試都沒有：各測試關沒有上傳 junit 報告？")
    return {"schema": SCHEMA, "sha": sha, "groups": groups}


def count_tests(inventory: dict) -> int:
    return sum(len(g["tests"]) for g in inventory["groups"].values())


def fingerprint(inventory: dict) -> str:
    """名單內容的 sha256，不含 commit：兩輪的這一行相同，就是名單一支不差。"""
    text = json.dumps(inventory["groups"], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------- 比對


@dataclass
class GroupDiff:
    name: str
    before: dict[str, list[str]] | None
    now: dict[str, list[str]] | None
    missing: list[str]
    newly_skipped: list[str]


@dataclass
class Comparison:
    groups: list[GroupDiff] = field(default_factory=list)

    @property
    def missing(self) -> int:
        return sum(len(g.missing) for g in self.groups)

    @property
    def newly_skipped(self) -> int:
        return sum(len(g.newly_skipped) for g in self.groups)

    @property
    def weakened(self) -> bool:
        return self.missing > 0 or self.newly_skipped > 0


def compare(baseline: dict, current: dict) -> Comparison:
    """少了＝基準有、這次沒有；新跳過＝這次跳過、基準時沒跳過（含這次才加的測試）。"""
    for inventory in (baseline, current):
        if inventory["schema"] != SCHEMA:
            raise ValueError(f"不認得的名單格式 schema={inventory['schema']}")
    empty: dict[str, list[str]] = {"tests": [], "skipped": []}
    result = Comparison()
    for name in sorted(baseline["groups"].keys() | current["groups"].keys()):
        before = baseline["groups"].get(name)
        now = current["groups"].get(name)
        old, new = before or empty, now or empty
        result.groups.append(
            GroupDiff(
                name=name,
                before=before,
                now=now,
                missing=sorted(set(old["tests"]) - set(new["tests"])),
                newly_skipped=sorted(set(new["skipped"]) - set(old["skipped"])),
            )
        )
    return result


# ---------------------------------------------------------------- 問 GitHub


class ApiError(Exception):
    def __init__(self, status: int | None, detail: str):
        super().__init__(detail)
        self.status = status  # None：沒拿到回應（連不上）

    @property
    def kind(self) -> str:
        if self.status is None or self.status == 429 or self.status >= 500:
            return "retry"
        return "not-found" if self.status in (404, 410) else "fatal"


class NoBaseline(Exception):
    """那顆 main 沒有名單可比。訊息是給人看的原因。"""


def gh_api(path: str) -> bytes:
    done = subprocess.run(["gh", "api", path], capture_output=True, check=False)
    if done.returncode == 0:
        return done.stdout
    stderr = done.stderr.decode(errors="replace").strip()
    status = HTTP_STATUS_RE.search(stderr)
    raise ApiError(int(status.group(1)) if status else None, f"gh api {path}：{stderr}")


class GitHub:
    def __init__(
        self,
        repo: str,
        call: Callable[[str], bytes] = gh_api,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.repo = repo
        self._call = call
        self._sleep = sleep
        self._clock = clock

    def get(self, path: str) -> bytes:
        for attempt in range(RETRIES + 1):
            try:
                return self._call(f"repos/{self.repo}/{path}")
            except ApiError as error:
                if error.kind != "retry" or attempt == RETRIES:
                    raise
                print(f"第 {attempt + 1} 次失敗，{RETRY_SECONDS} 秒後再試：{error}")
                self._sleep(RETRY_SECONDS)
        raise AssertionError("走不到這裡")

    def labels(self, pr: int) -> set[str]:
        """PR 現在的標籤。不讀觸發事件的內容：那是舊的，加標籤後重跑會讀不到。"""
        return {x["name"] for x in json.loads(self.get(f"issues/{pr}/labels?per_page=100"))}

    def baseline(self, sha: str) -> dict:
        """`sha` 那顆 main 的名單；那輪還在跑就等，真的沒有就丟 `NoBaseline`。"""
        try:
            return self._baseline(sha)
        except ApiError as error:
            if error.kind == "not-found":
                raise NoBaseline(f"GitHub 回 {error.status}：{error}") from error
            raise

    def _baseline(self, sha: str) -> dict:
        deadline = self._clock() + WAIT_SECONDS
        query = f"actions/workflows/{WORKFLOW_FILE}/runs?head_sha={sha}&event=push&branch=main"
        while True:
            runs = json.loads(self.get(query))["workflow_runs"]
            if not runs:
                raise NoBaseline("那顆 commit 在 main 上沒有跑過 CI")
            run = max(runs, key=lambda r: r["id"])
            # 先看附件再看那輪跑完沒：名單一上傳就能用，不必等整輪結束。那輪的測試
            # 有紅也照用——main 常隔幾週才合一次，一次偶發失敗不該讓這段期間都沒得比。
            path = f"actions/runs/{run['id']}/artifacts?name={INVENTORY_ARTIFACT}&per_page=100"
            artifacts = json.loads(self.get(path))["artifacts"]
            usable = [a for a in artifacts if not a["expired"]]
            if usable:
                newest = max(usable, key=lambda a: a["created_at"])
                return self._download(newest["id"])
            if artifacts:
                raise NoBaseline("那輪的名單已經過期（保留 90 天）")
            if run["status"] == "completed":
                raise NoBaseline("那輪 CI 沒有留下名單")
            if self._clock() >= deadline:
                raise NoBaseline(f"等了 {WAIT_SECONDS // 60} 分，那輪 CI 還沒跑完")
            print(f"main 那輪還在跑（{run['html_url']}），{POLL_SECONDS} 秒後再看")
            self._sleep(POLL_SECONDS)

    def _download(self, artifact_id: int) -> dict:
        with zipfile.ZipFile(io.BytesIO(self.get(f"actions/artifacts/{artifact_id}/zip"))) as z:
            return json.loads(z.read(INVENTORY_FILE))


# ---------------------------------------------------------------- 摘要


def _cell(group: dict[str, list[str]] | None) -> str:
    if group is None:
        return "沒有這組"
    skipped = f"（跳過 {len(group['skipped'])}）" if group["skipped"] else ""
    return f"{len(group['tests'])}{skipped}"


def _table(result: Comparison) -> list[str]:
    lines = ["| 測試組 | 那時 | 這次 | 少了 | 新跳過 |", "|---|---|---|---|---|"]
    for g in result.groups:
        cells = (g.name, _cell(g.before), _cell(g.now), len(g.missing), len(g.newly_skipped))
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return lines


def _code(text: str) -> str:
    """測試名稱來自 PR，包成行內程式碼，並換掉會斷行或提早收尾的字元。"""
    return "`" + "".join(c if c.isprintable() and c != "`" else "?" for c in text) + "`"


def _details(result: Comparison) -> list[str]:
    lines = []
    if result.missing:
        lines += ["", "少了的測試："]
        for g in result.groups:
            if g.missing and g.now is None:
                lines.append(
                    f"- {g.name} 整組 {len(g.missing)} 支：沒有產出測試報告，"
                    "通常是那一關還沒跑到 pytest 就失敗了，先修那一關"
                )
            else:
                lines += [f"- {_code(f'{g.name}::{t}')}" for t in g.missing]
    if result.newly_skipped:
        lines += ["", "新跳過的測試："]
        lines += [f"- {_code(f'{g.name}::{t}')}" for g in result.groups for t in g.newly_skipped]
    return lines


def _groups_without_baseline(result: Comparison) -> str:
    """基準沒有的組：新套件，或 main 那輪那一關沒跑到 pytest。後者刪了測試也看不出來。"""
    names = "、".join(g.name for g in result.groups if g.before is None)
    return f"基準沒有 {names} 這組，這組少了測試的話這次抓不到" if names else ""


def _headline(result: Comparison, current: dict, baseline_sha: str) -> str:
    return (
        f"比了 {len(result.groups)} 組、{count_tests(current)} 支，少了 {result.missing}、"
        f"新跳過 {result.newly_skipped}，基準 {baseline_sha[:7]}"
    )


def judge(baseline: dict, current: dict, labels: Callable[[], set[str]]) -> tuple[bool, str]:
    """（過不過, 摘要）。有少才去讀標籤：沒少的 PR 不必多一個會失敗的呼叫。"""
    result = compare(baseline, current)
    allowed = result.weakened and ALLOW_LABEL in labels()
    passed = not result.weakened or allowed
    verdict = "過" if not result.weakened else "有標籤放行" if allowed else "沒過"
    lines = [
        f"### {CHECK_NAME}：{verdict}",
        "",
        _headline(result, current, baseline["sha"]) + "（這一輪把 PR 合上去的那顆 main）",
        "",
        *_table(result),
        *_details(result),
    ]
    if unguarded := _groups_without_baseline(result):
        lines += ["", f"注意：{unguarded}。"]
    if allowed:
        lines += ["", f"PR 有 `{ALLOW_LABEL}` 標籤，所以不擋；上面列的要由審查確認是刻意的。"]
    elif not passed:
        lines += [
            "",
            f"確定要刪、要改名、要新加會跳過的測試：在 PR 加上標籤 `{ALLOW_LABEL}`，"
            "再按這一輪的「Re-run failed jobs」。",
        ]
    return passed, "\n".join(lines) + "\n"


def no_baseline_summary(current: dict, sha: str, reason: str) -> str:
    """沒有基準時拿這一輪的名單當基準跑一次比對：證明比對本身會動，也列出這次的支數。"""
    result = compare(current, current)
    lines = [
        f"### {CHECK_NAME}：沒有基準可比，這次不擋",
        "",
        f"找不到 main {sha[:7]} 的測試名單：{reason}。刪掉或跳過的測試這次抓不到，要靠審查看。",
        "",
        "下表是拿這一輪自己的名單比自己，只用來看支數：",
        _headline(result, current, current["sha"]),
        "",
        *_table(result),
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 指令


def run_build(args: argparse.Namespace) -> int:
    inventory = build_inventory(args.junit_dir, args.sha)
    args.out.write_text(json.dumps(inventory, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, group in inventory["groups"].items():
        print(f"{name}：{_cell(group)}")
    print(f"名單 sha256={fingerprint(inventory)}、{count_tests(inventory)} 支")
    return 0


def run_compare(args: argparse.Namespace, github: GitHub) -> int:
    current = json.loads(args.current.read_text(encoding="utf-8"))
    try:
        baseline = github.baseline(args.base_sha)
        passed, summary = judge(baseline, current, lambda: github.labels(args.pr))
        if unguarded := _groups_without_baseline(compare(baseline, current)):
            print(f"::warning title={CHECK_NAME}::{unguarded}")
    except NoBaseline as error:
        print(f"::warning title={CHECK_NAME}::沒有基準可比，這次不擋：{error}")
        passed, summary = True, no_baseline_summary(current, args.base_sha, str(error))
    except ApiError as error:
        hint = (
            "GitHub 暫時不通，重跑這一關"
            if error.kind == "retry"
            else "GitHub 拒絕這個請求，檢查這一關的 permissions"
        )
        print(f"::error title={CHECK_NAME}::{hint}（{error}）")
        passed = False
        summary = f"### {CHECK_NAME}：沒過\n\n沒比成：{hint}。\n\n{_code(str(error))}\n"
    if args.note:
        summary += f"\n{args.note}\n"
    print(summary)
    with args.summary.open("a", encoding="utf-8") as f:
        f.write(summary)
    return 0 if passed else 1


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="junit 報告 → 名單")
    build.add_argument("--junit-dir", type=Path, required=True)
    build.add_argument("--sha", required=True, help="這一輪跑的 commit")
    build.add_argument("--out", type=Path, required=True)
    comparing = commands.add_parser("compare", help="跟 main 的名單比")
    comparing.add_argument("--current", type=Path, required=True)
    comparing.add_argument("--base-sha", required=True, help="這一輪把 PR 合上去的那顆 main")
    comparing.add_argument("--repo", required=True, help="owner/name")
    comparing.add_argument("--pr", type=int, required=True)
    comparing.add_argument("--summary", type=Path, required=True)
    comparing.add_argument("--note", default="", help="附在摘要最後的一句話")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.command == "build":
        return run_build(args)
    return run_compare(args, GitHub(args.repo))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

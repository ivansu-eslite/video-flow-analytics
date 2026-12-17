"""測試名單比對（.github/scripts/test_inventory.py）的測試。

junit 報告與名單是手寫的假資料，GitHub 的回應由 `FakeGitHub` 按路徑回放；從「解析報告」到
「結束碼與摘要」都是真的程式。

保護不到：
- GitHub API 真實的回應長相、gh 的錯誤訊息格式變了：靠 PR 上實跑。
- ci.yml 的 test-inventory 關有沒有把參數接對：這裡只核對附件名、標籤名兩邊一致。
- 測試數量沒變、內容被掏空（中間插 `return`、檢查包成字串）：名單看不出來，靠審查。
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / ".github" / "scripts" / "test_inventory.py"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
CLAUDE_MD = REPO_ROOT / "CLAUDE.md"

spec = importlib.util.spec_from_file_location("inventory_script", SCRIPT)
inv = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = inv  # dataclass 解析型別時要從 sys.modules 找得到自己
spec.loader.exec_module(inv)

BASE_SHA = "a1b2c3d4" + "0" * 32
PR_SHA = "e5f6a7b8" + "0" * 32


def _inventory(sha: str, **groups: dict[str, str]) -> dict:
    """`_inventory(sha, zone={"t1": "run", "t2": "skip"})`"""
    return {
        "schema": inv.SCHEMA,
        "sha": sha,
        "groups": {
            name: {
                "tests": sorted(tests),
                "skipped": sorted(t for t, state in tests.items() if state == "skip"),
            }
            for name, tests in groups.items()
        },
    }


# ---------------------------------------------------------------- 比對規則

BASE = {"t::a": "run", "t::b": "run", "t::gpu": "skip"}
RULES = {
    # 名稱: (這次的名單, 少了, 新跳過)
    "一模一樣（原本就跳過的照樣跳過）": (BASE, [], []),
    "刪一支": ({"t::b": "run", "t::gpu": "skip"}, ["t::a"], []),
    "改名": ({"t::a": "run", "t::b2": "run", "t::gpu": "skip"}, ["t::b"], []),
    "原本有跑、這次跳過": ({**BASE, "t::a": "skip"}, [], ["t::a"]),
    "新加一支就跳過": ({**BASE, "t::new": "skip"}, [], ["t::new"]),
    "原本跳過的那支不見了": ({"t::a": "run", "t::b": "run"}, ["t::gpu"], []),
    "原本跳過、這次有跑": ({**BASE, "t::gpu": "run"}, [], []),
    "只多了新測試": ({**BASE, "t::new": "run"}, [], []),
    "刪一支、另加一支不相干的": (
        {"t::b": "run", "t::gpu": "skip", "t::new": "run"},
        ["t::a"],
        [],
    ),
}


@pytest.mark.parametrize(("now", "missing", "skipped"), RULES.values(), ids=RULES.keys())
def test_judge_rules(now, missing, skipped):
    baseline, current = _inventory(BASE_SHA, zone=BASE), _inventory(PR_SHA, zone=now)
    (group,) = inv.compare(baseline, current).groups
    assert (group.missing, group.newly_skipped) == (missing, skipped)
    passed, summary = inv.judge(baseline, current, lambda: set())
    assert passed is (not missing and not skipped)
    for test in missing + skipped:
        assert f"`zone::{test}`" in summary
    assert (inv.ALLOW_LABEL in summary) is (not passed), "紅的時候才要印怎麼放行"


def test_allow_label_passes_but_still_lists_tests():
    baseline = _inventory(BASE_SHA, zone=BASE)
    current = _inventory(PR_SHA, zone={"t::b": "run", "t::gpu": "skip"})
    passed, summary = inv.judge(baseline, current, lambda: {"bug", inv.ALLOW_LABEL})
    assert passed
    assert "`zone::t::a`" in summary
    assert not inv.judge(baseline, current, lambda: {"bug"})[0], "別的標籤不能放行"


def test_group_without_report_counts_as_all_missing():
    baseline = _inventory(BASE_SHA, zone=BASE, line={"t::x": "run"})
    current = _inventory(PR_SHA, line={"t::x": "run"})
    result = inv.compare(baseline, current)
    assert result.missing == len(BASE)
    passed, summary = inv.judge(baseline, current, lambda: set())
    assert not passed
    assert "zone 整組 3 支" in summary


def test_group_missing_from_baseline_is_called_out(tmp_path, capsys):
    """main 那輪某一關沒跑到 pytest 時，那組沒得比；要看得出來，不能安靜地綠。"""
    routes = _routes(zip=_zip(_inventory(BASE_SHA, line={"t::x": "run"})))
    _, summary = _compare(tmp_path, FakeGitHub(routes), {"t::a": "run"})
    assert "基準沒有 zone 這組" in summary
    assert "::warning" in capsys.readouterr().out
    (tmp_path / "summary.md").unlink()  # 摘要是附加寫入，清掉上一次的
    _, summary = _compare(tmp_path, FakeGitHub(_routes()), BASE)
    assert "基準沒有" not in summary
    assert "::warning" not in capsys.readouterr().out


def test_unknown_schema_is_an_error():
    with pytest.raises(ValueError):
        inv.compare(_inventory(BASE_SHA) | {"schema": 99}, _inventory(PR_SHA))


def test_summary_keeps_test_names_on_one_line():
    """測試名稱由 PR 決定，不能在 log 裡自成一行變成 `::指令::`。"""
    name = "t::a[\n::error::x`]"
    baseline = _inventory(BASE_SHA, zone={name: "run", "t::b": "run"})
    _, summary = inv.judge(baseline, _inventory(PR_SHA, zone={"t::b": "run"}), lambda: set())
    assert not any(line.startswith("::") for line in summary.splitlines())


# ---------------------------------------------------------------- 整理名單

JUNIT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest">
<testcase classname="tests.test_a" name="test_x" />
<testcase classname="tests.test_a" name="test_p[1-&quot;cam&quot;]" />
<testcase classname="tests.test_b" name="test_x"><failure message="boom" /></testcase>
<testcase classname="tests.test_b" name="test_gpu"><skipped type="pytest.skip" /></testcase>
<testcase classname="tests.test_b" name="test_bad"><skipped type="pytest.xfail" /></testcase>
<testcase classname="" name="tests.test_c"><skipped type="pytest.skip" /></testcase>
<testcase classname="" name="tests.test_d"><error message="collection failure" /></testcase>
</testsuite></testsuites>"""


def test_parse_junit():
    assert inv.parse_junit(JUNIT) == {
        "tests": [
            "::tests.test_c",  # 整個檔跳過
            'tests.test_a::test_p[1-"cam"]',
            "tests.test_a::test_x",
            "tests.test_b::test_bad",
            "tests.test_b::test_gpu",
            "tests.test_b::test_x",  # 失敗的也算在；同名但不同檔，算兩支
        ],
        "skipped": ["::tests.test_c", "tests.test_b::test_bad", "tests.test_b::test_gpu"],
    }


def test_build_writes_one_group_per_report(tmp_path, capsys):
    junit = tmp_path / "junit"
    junit.mkdir()
    (junit / "libs-vfa_config.xml").write_text(JUNIT, encoding="utf-8")
    (junit / "zone_mapping.xml").write_text(JUNIT, encoding="utf-8")
    out = tmp_path / "inventory.json"
    argv = ["build", "--junit-dir", str(junit), "--sha", PR_SHA, "--out", str(out)]
    assert inv.main(argv) == 0
    inventory = json.loads(out.read_text(encoding="utf-8"))
    assert list(inventory["groups"]) == ["libs-vfa_config", "zone_mapping"]
    assert f"sha256={inv.fingerprint(inventory)}、12 支" in capsys.readouterr().out


def test_build_fails_when_there_are_no_tests(tmp_path):
    """空名單存成基準的話，之後的 PR 刪什麼都不會被抓到。"""
    with pytest.raises(SystemExit):
        inv.build_inventory(tmp_path, PR_SHA)


def test_fingerprint_follows_tests_not_commit():
    one, other = _inventory(BASE_SHA, zone=BASE), _inventory(PR_SHA, zone=BASE)
    assert inv.fingerprint(one) == inv.fingerprint(other)
    assert inv.fingerprint(one) != inv.fingerprint(_inventory(BASE_SHA, zone={"t::a": "run"}))


# ---------------------------------------------------------------- 找基準、結束碼


class FakeGitHub:
    """按路徑片段回放；值是例外就丟出來，是清單就一次吐一個（最後一個重複用）。"""

    def __init__(self, routes: dict[str, object]):
        self.routes = routes
        self.calls: list[str] = []
        self.now = 0.0

    def call(self, path: str) -> bytes:
        self.calls.append(path)
        for fragment, answer in self.routes.items():
            if fragment in path:
                if isinstance(answer, list):
                    answer = answer.pop(0) if len(answer) > 1 else answer[0]
                if isinstance(answer, Exception):
                    raise answer
                return answer if isinstance(answer, bytes) else json.dumps(answer).encode()
        raise AssertionError(f"沒準備這個路徑的回應：{path}")

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def client(self) -> inv.GitHub:
        return inv.GitHub("o/r", call=self.call, sleep=self.sleep, clock=lambda: self.now)


def _runs(status: str) -> dict:
    return {"workflow_runs": [{"id": 7, "status": status, "html_url": "https://x/7"}]}


def _artifacts(*expired: bool) -> dict:
    return {
        "artifacts": [
            {"id": 90 + i, "expired": e, "created_at": f"2026-01-0{i + 1}T00:00:00Z"}
            for i, e in enumerate(expired)
        ]
    }


def _zip(inventory: dict) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr(inv.INVENTORY_FILE, json.dumps(inventory))
    return buffer.getvalue()


BASELINE_ZIP = _zip(_inventory(BASE_SHA, zone=BASE))


def _routes(**changes: object) -> dict[str, object]:
    """預設：main 那輪跑完、名單在、PR 沒標籤。"""
    return {
        "labels": changes.get("labels", [[]]),
        "/zip": changes.get("zip", BASELINE_ZIP),
        "/artifacts?": changes.get("artifacts", _artifacts(False)),
        "/runs?": changes.get("runs", _runs("completed")),
    }


def _compare(tmp_path: Path, fake: FakeGitHub, now: dict[str, str]) -> tuple[int, str]:
    current, summary = tmp_path / "inventory.json", tmp_path / "summary.md"
    current.write_text(json.dumps(_inventory(PR_SHA, zone=now)), encoding="utf-8")
    args = inv.parse_args(
        ["compare", "--current", str(current), "--base-sha", BASE_SHA]
        + ["--repo", "o/r", "--pr", "12", "--summary", str(summary), "--note", "附註一句"]
    )
    code = inv.run_compare(args, fake.client())
    text = summary.read_text(encoding="utf-8")
    assert "附註一句" in text
    return code, text


ONE_DELETED = {"t::b": "run", "t::gpu": "skip"}


def test_compare_exit_code_follows_the_result(tmp_path):
    fake = FakeGitHub(_routes())
    assert _compare(tmp_path, fake, BASE)[0] == 0
    assert not any("labels" in c for c in fake.calls), "沒少就不必讀標籤"
    assert any(f"head_sha={BASE_SHA}&event=push&branch=main" in c for c in fake.calls)
    assert _compare(tmp_path, FakeGitHub(_routes()), ONE_DELETED)[0] == 1
    labelled = FakeGitHub(_routes(labels=[[{"name": inv.ALLOW_LABEL}]]))
    assert _compare(tmp_path, labelled, ONE_DELETED)[0] == 0
    assert any("issues/12/labels" in c for c in labelled.calls)


NO_BASELINE = {
    "main 那顆沒跑過 CI": (_routes(runs={"workflow_runs": []}), "沒有跑過 CI"),
    "那輪沒留下名單": (_routes(artifacts=_artifacts()), "沒有留下名單"),
    "附件過期": (_routes(artifacts=_artifacts(True)), "過期"),
    "列出時還在、下載時過期": (_routes(zip=inv.ApiError(410, "Gone")), "410"),
    "404": (_routes(runs=inv.ApiError(404, "Not Found")), "404"),
    "等滿還沒跑完": (_routes(runs=_runs("in_progress"), artifacts=_artifacts()), "還沒跑完"),
}


@pytest.mark.parametrize(("routes", "reason"), NO_BASELINE.values(), ids=NO_BASELINE.keys())
def test_no_baseline_warns_and_passes(tmp_path, capsys, routes, reason):
    fake = FakeGitHub(routes)
    code, summary = _compare(tmp_path, fake, ONE_DELETED)
    assert code == 0
    assert reason in summary
    assert "少了 0、新跳過 0" in summary, "拿自己比自己，原本就跳過的不能算成新跳過"
    assert "::warning" in capsys.readouterr().out
    assert fake.now <= inv.WAIT_SECONDS


def test_waits_for_main_run_still_in_progress(tmp_path):
    """PR 剛跟上 main 時 main 那輪還在跑：要等到名單出現再比，不能當成沒有基準。"""
    fake = FakeGitHub(
        _routes(runs=_runs("in_progress"), artifacts=[_artifacts(), _artifacts(False)])
    )
    assert _compare(tmp_path, fake, ONE_DELETED)[0] == 1
    assert fake.now == inv.POLL_SECONDS


def test_uses_newest_unexpired_artifact(tmp_path):
    fake = FakeGitHub(_routes(artifacts=_artifacts(False, False, True)))
    _compare(tmp_path, fake, BASE)
    assert any("artifacts/91/zip" in c for c in fake.calls)


@pytest.mark.parametrize("route", ["runs", "artifacts", "zip", "labels"])
@pytest.mark.parametrize("status", [401, 403, 422])
def test_rejected_request_fails_without_retry(tmp_path, route, status):
    fake = FakeGitHub(_routes(**{route: inv.ApiError(status, "nope")}))
    code, summary = _compare(tmp_path, fake, ONE_DELETED)
    assert code == 1
    assert "permissions" in summary
    assert len(fake.calls) == len(set(fake.calls)), "重打也一樣的錯誤只能發一次"


@pytest.mark.parametrize("status", [None, 429, 500, 503])
def test_unreachable_github_retries_then_fails(tmp_path, status):
    fake = FakeGitHub(_routes(runs=inv.ApiError(status, "down")))
    code, summary = _compare(tmp_path, fake, BASE)
    assert code == 1
    assert "重跑這一關" in summary
    assert len(fake.calls) == 1 + inv.RETRIES


def test_recovers_after_one_failure(tmp_path):
    fake = FakeGitHub(_routes(runs=[inv.ApiError(502, "bad gateway"), _runs("completed")]))
    assert _compare(tmp_path, fake, BASE)[0] == 0


def test_missing_pr_is_not_mistaken_for_no_baseline(tmp_path):
    """404 只有在找名單時代表「沒有基準」；讀標籤拿到 404 還放行就是漏擋。"""
    fake = FakeGitHub(_routes(labels=inv.ApiError(404, "Not Found")))
    assert _compare(tmp_path, fake, ONE_DELETED)[0] == 1


GH_ERRORS = {
    "gh: Not Found (HTTP 404)": "not-found",
    "gh: Resource not accessible by integration (HTTP 403)": "fatal",
    "gh: Server Error (HTTP 502)": "retry",
    "gh: HTTP 401 (https://api.github.com/x)": "fatal",
    "error connecting to api.github.com": "retry",
}


@pytest.mark.parametrize(("stderr", "kind"), GH_ERRORS.items())
def test_gh_error_text_is_classified(tmp_path, monkeypatch, stderr, kind):
    fake_gh = tmp_path / "gh"
    fake_gh.write_text(f"#!/bin/sh\necho '{stderr}' >&2\nexit 1\n", encoding="utf-8")
    fake_gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    with pytest.raises(inv.ApiError) as caught:
        inv.gh_api("repos/o/r")
    assert caught.value.kind == kind


# ---------------------------------------------------------------- 跟 ci.yml、CLAUDE.md 一致


def _steps(job_id: str) -> list[dict]:
    return yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"][job_id]["steps"]


def _uploads(job_id: str) -> list[dict]:
    return [s["with"] for s in _steps(job_id) if "upload-artifact@" in s.get("uses", "")]


def test_ci_uploads_the_artifact_the_script_looks_for():
    """名字對不上時每個 PR 都會「找不到基準」而放行，只剩一行警告。"""
    (upload,) = _uploads("test-inventory")
    assert upload["name"] == inv.INVENTORY_ARTIFACT
    assert Path(upload["path"]).name == inv.INVENTORY_FILE
    assert CI_WORKFLOW.name == inv.WORKFLOW_FILE


def test_every_pytest_job_hands_in_its_report():
    """新增的測試關沒交報告的話，那一組的測試刪了也沒人知道。"""
    jobs = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    testing = {
        job_id: [s["run"] for s in job["steps"] if " pytest" in s.get("run", "")]
        for job_id, job in jobs.items()
    }
    testing = {job_id: runs for job_id, runs in testing.items() if runs}
    assert testing, "ci.yml 找不到跑 pytest 的關，掃描方式失效了"
    (download,) = [s["with"] for s in _steps("test-inventory") if "download-" in s.get("uses", "")]
    prefix = download["pattern"].removesuffix("*")
    for job_id, runs in testing.items():
        (upload,) = _uploads(job_id)
        group = upload["name"].removeprefix(prefix)
        assert upload["name"].startswith(prefix), job_id
        assert all(f'--junitxml="$RUNNER_TEMP/junit/{group}.xml"' in run for run in runs), job_id
        assert job_id in jobs["test-inventory"]["needs"], job_id


def test_ci_takes_the_script_from_main_and_runs_after_failures():
    """這幾處改掉時 CI 照樣綠，只是不再守：改用 PR 自己的比對程式、有一關紅就跳過、權限不夠。"""
    job = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"]["test-inventory"]
    assert "!cancelled()" in job["if"]
    assert job["permissions"] == {"contents": "read", "actions": "read", "pull-requests": "read"}
    (pick,) = [s["run"] for s in job["steps"] if s.get("id") == "script"]
    assert 'git show "HEAD^1:$SCRIPT"' in pick
    (checkout,) = [s["with"] for s in job["steps"] if "checkout@" in s.get("uses", "")]
    assert checkout["fetch-depth"] == 2, "深度 1 拿不到 HEAD^1"


def test_claude_md_names_the_allow_label():
    assert f"`{inv.ALLOW_LABEL}`" in CLAUDE_MD.read_text(encoding="utf-8")

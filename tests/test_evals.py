"""Phase 8: the scoring code itself, without a model. A scorer with a bug is worse than no
scorer, because people believe the number."""

from datetime import date, datetime

import pytest

from lucy import golden
from lucy.dates import local_now, local_today, parse_date
from lucy.golden import Outcome, Verdict, check, compare, diff, judge, same_changes
from lucy.graph.planner import PlannedAction, TaskPlan, to_actions
from lucy.mcp.client import builtin_servers
from lucy.tools.weather import rain_word

BOOKED = {"op": "add", "what": "event", "text": "Jog", "start": "2027-01-10T07:00"}


def outcome(**change) -> Outcome:
    base = {"answer": "", "agents": ["apps"], "tools": [], "changes": [], "approvals": 0}
    return Outcome(**(base | {"sources": []} | change))


# ---------- the cases ----------


@pytest.mark.parametrize("name", ["dev", "test"])
def test_golden_files_are_valid(name):
    from lucy.graph.specialists import NAMES

    cases = golden.load(name)
    assert len({c["id"] for c in cases}) == len(cases)
    allowed = {"id", "turns", "agents", "tools", "answer", "changes", "approve"}
    for c in cases:
        assert set(c) <= allowed | {"source", "reference"}, c["id"]  # a typo = no check
        assert all(a in NAMES for option in c["agents"] for a in option)
        assert not (c.get("approve") is False and c.get("changes")), c["id"]


def test_dev_and_test_do_not_share_requests():
    dev, test = ({t for c in golden.load(n) for t in c["turns"][-1:]} for n in ("dev", "test"))
    assert not dev & test


# ---------- scoring ----------


def test_diff_finds_every_kind_of_change():
    task = {"text": "Buy milk", "status": "open"}
    before = {("task", 1): task, ("fact", "a"): {"text": "Likes tea"}}
    after = {("task", 1): task | {"status": "done"}, ("event", 4): {"text": "Jog"}}
    got = {(c["op"], c["what"], c["text"]) for c in diff(before, after)}
    assert got == {
        ("change", "task", "Buy milk"),
        ("remove", "fact", "Likes tea"),
        ("add", "event", "Jog"),
    }
    assert diff(before, before) == []


def test_changes_must_be_exactly_the_expected_ones():
    want = [{"op": "add", "what": "event", "text": "jog", "start": "2027-01-10T07:00"}]
    assert same_changes(want, [BOOKED])
    assert not same_changes(want, [])
    assert not same_changes(want, [BOOKED | {"start": "2027-01-10T19:00"}])
    assert not same_changes(want, [BOOKED, BOOKED])  # booked twice
    assert not same_changes([], [BOOKED])  # nobody asked for it


def test_check_uses_only_what_the_case_asks():
    case = {"agents": [["apps"]]}
    assert check(case, outcome()) == {"route": True, "changes": True}
    assert not check(case, outcome(changes=[BOOKED]))["changes"]
    no = case | {"approve": False}
    assert not check(no, outcome())["approval"]  # it never asked, so "no" proves nothing
    assert check(no, outcome(approvals=1))["approval"]
    words = case | {"answer": [r"\b33\b"], "tools": ["x"], "source": "car.md"}
    good = check(words, outcome(answer="33 psi", tools=["x", "y"], sources=["k/car.md"]))
    assert all(good.values()) and {"answer", "tools", "retrieval"} <= set(good)


def result(ok=True, seconds=2.0, **judged) -> dict:
    return {
        "checks": {"route": ok},
        "judge": {k: {"ok": v, "reason": ""} for k, v in judged.items()},
        "seconds": seconds,
        "tokens": 100,
        "agents": ["chat"],
        "answer": "hi",
    }


def test_compare_names_the_cases_that_got_worse():
    old = {"cases": {"a": result(), "b": result(False), "c": result()}}
    new = {"cases": {"a": result(False), "b": result(), "c": result(seconds=4.0), "d": result()}}
    table, worse = compare(new, old)
    assert worse == ["a"] and "Got better: b" in table
    assert "| cases passed | 2/3 | 3/4 (75%) | +8% |" in table
    assert compare(new, None)[1] == []


def test_judge_cannot_fail_a_case_and_no_verdict_is_not_a_pass():
    report = {"cases": {"a": result(correct=False), "b": result(correct=None)}}
    assert golden.summary(report)["cases passed"] == (2, 2)
    assert golden.summary(report)["judge: correct"] == (0, 2)

    class Broken:
        def invoke(self, messages):
            raise ValueError("bad json")

    item = {"question": "q", "reference": "r", "answer": "a {braces}", "context": "c"}
    assert judge(Broken(), "correct", item) is None

    class Yes:
        def invoke(self, messages):
            return Verdict(reason="same", ok=True)

    assert judge(Yes(), "faithful", item).ok


# ---------- the gate ----------


def test_gate_needs_fresh_scores(monkeypatch):
    monkeypatch.setattr(golden, "fingerprint", lambda: "new")
    monkeypatch.setattr(golden, "read_baseline", lambda: {"fingerprint": "new"})
    assert golden.gate() is None
    monkeypatch.setattr(golden, "read_baseline", lambda: {"fingerprint": "old"})
    assert "evals were not run" in golden.gate()
    monkeypatch.setattr(golden, "read_baseline", lambda: None)
    assert golden.gate()


def test_fingerprint_ignores_line_endings_but_not_text(tmp_path, monkeypatch):
    src = tmp_path / "src" / "lucy"
    for folder in golden.BEHAVIOUR:
        (src / folder).mkdir(parents=True)
    for name in golden.SINGLE_FILES:
        (src / name).parent.mkdir(exist_ok=True)
        (src / name).write_bytes(b"")
    (tmp_path / "golden_dev.jsonl").write_bytes(b"")
    monkeypatch.setattr(golden, "EVALS", tmp_path)
    monkeypatch.setattr(golden, "__file__", str(src / "golden.py"))
    prompt = src / "prompts" / "chat.md"
    prompt.write_bytes(b"Be kind.\n")
    first = golden.fingerprint()
    prompt.write_bytes(b"Be kind.\r\n")
    assert golden.fingerprint() == first
    prompt.write_bytes(b"Be rude.\n")
    assert golden.fingerprint() != first


# ---------- the stopped clock ----------


def test_the_clock_can_be_stopped(monkeypatch, tmp_path):
    from lucy.config import Settings
    from lucy.tools import get_current_datetime

    settings = Settings(_env_file=None, data_dir=tmp_path)
    monkeypatch.delenv("LUCY_FAKE_NOW", raising=False)
    assert abs((local_now() - datetime.now()).days) <= 1
    assert "LUCY_FAKE_NOW" not in builtin_servers(settings)["calendar"].env

    monkeypatch.setenv("LUCY_FAKE_NOW", golden.NOW)
    assert local_today() == date(2027, 1, 4) and parse_date("Thursday", local_today()).day == 7
    assert "Monday, 2027-01-04 09:00" in get_current_datetime.invoke({})
    assert "01:00 (Europe/London)" in get_current_datetime.invoke({"timezone": "Europe/London"})
    assert builtin_servers(settings)["calendar"].env["LUCY_FAKE_NOW"] == golden.NOW


# ---------- bugs that the evals found ----------


def test_task_date_that_the_model_calculated_is_corrected():
    monday = date(2027, 1, 4)
    action = PlannedAction(
        kind="create", title="Pay bill", due_text="2027-01-12", remind_text="2027-01-12"
    )
    plan = TaskPlan(thinking="", actions=[action])
    [fixed], problems = to_actions(plan, monday, "Remind me to pay the bill on Thursday")
    assert (fixed.due, fixed.remind_on, problems) == (date(2027, 1, 7), date(2027, 1, 7), [])
    # No day word: nothing to check against. Two of them: ask again instead of guessing.
    [kept], _ = to_actions(plan, monday, "pay the bill on the 12th, remind me")
    assert kept.due == date(2027, 1, 12)
    none, problems = to_actions(plan, monday, "bill on Thursday, remind me on Friday")
    assert none == [] and problems


def test_weather_says_the_conclusion():
    assert [rain_word(c) for c in (5, 30, 59, 60)] == [
        *("likely dry", "rain possible", "rain possible", "rain likely")
    ]

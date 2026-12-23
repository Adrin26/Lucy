"""Phase 8: run whole requests and score what really happened.

Each golden case is a conversation in a small fictional world (3 tasks, 3 events, 2 facts,
the sample notes, a stopped clock and a fixed weather forecast). The score comes from:

- code checks: the route, the tools, the words in the answer, the approval, and above all
  the CHANGES to tasks, calendar and memory. A case without "changes" must change nothing.
- a judge (the model with a yes/no question) for what code cannot check: does the answer
  agree with the reference, and is every claim supported by the notes? The judge is
  measured against hand labels (`python -m lucy.evals judge`) and never fails a run.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from lucy.config import Settings
from lucy.tools import calculator, get_current_datetime

ROOT = Path(__file__).resolve().parents[2]
EVALS = ROOT / "evals"
BASELINE = EVALS / "baseline.json"
REPORT = EVALS / "REPORT.md"
NOW = "2027-01-04T09:00"  # a Monday; every eval run happens at this moment
USER = "eval"
MAX_APPROVALS = 4  # stop a run that keeps asking

# ---------- the fictional world ----------

TASKS = [
    ("Renew road tax", "2027-03-15", "2027-03-08"),
    ("Buy milk", None, None),
    ("Submit claim form", "2027-01-08", None),
]
EVENTS = [
    ("Team meeting", "2027-01-05T10:00", 60, ""),
    ("Dentist", "2027-01-07T15:00", 60, ""),
    ("Lunch with Ali", "2027-01-08T13:00", 60, "Ali"),
]
FACTS = ["Prefers meetings after 10am", "Sister's name is Aisyah"]
FORECAST = [
    "Mon 2027-01-04: partly cloudy, 25-33°C, rain chance 25% (likely dry), rain 0.2 mm",
    "Tue 2027-01-05: partly cloudy, 25-33°C, rain chance 20% (likely dry), rain 0.0 mm",
    "Wed 2027-01-06: overcast, 24-32°C, rain chance 40% (rain possible), rain 1.0 mm",
    "Thu 2027-01-07: rain showers, 24-31°C, rain chance 80% (rain likely), rain 7.5 mm",
    "Fri 2027-01-08: rain showers, 24-31°C, rain chance 75% (rain likely), rain 6.1 mm",
    "Sat 2027-01-09: thunderstorm, 24-30°C, rain chance 95% (rain likely), rain 14.0 mm",
    "Sun 2027-01-10: clear sky, 25-34°C, rain chance 5% (likely dry), rain 0.0 mm",
]


def fixed_research_tools() -> list:
    """The real descriptions (the model reads those) with fixed answers."""
    from lucy import tools

    @tool(description=tools.get_weather_forecast.description)
    def get_weather_forecast(city: str, days: int = 7) -> str:
        lines = [f"- {line}" for line in FORECAST[: max(1, min(days, 7))]]
        if days < 7:
            lines.append(f"(Only {days} days. For a later day, call again with days=7.)")
        return "\n".join([f"Forecast for {city}, Malaysia:", *lines])

    @tool(description=tools.web_search.description)
    def web_search(query: str, max_results: int = 5) -> str:
        return (
            "1. LangGraph overview\n   https://example.com/langgraph\n   LangGraph is a "
            "low-level framework for building stateful, long-running agents as graphs."
            if "langgraph" in query.lower()
            else "No results found."
        )

    return [calculator, get_current_datetime, get_weather_forecast, web_search]


class World:
    """One Lucy with its own data folder. `reset` puts the start state back."""

    lucy = None  # set when it is open

    @staticmethod
    def notes(cases: list[dict], folder: Path) -> None:
        """Write the notes that these cases need into the (empty) folder."""
        shutil.copytree(ROOT / "examples" / "knowledge", folder)

    def research_tools(self) -> list:
        return fixed_research_tools()

    def run_case(self, case: dict, judge_llm=None) -> dict:
        return run_case(self, case, judge_llm)

    def reset(self) -> None:
        from lucy.calendar.store import CalendarStore
        from lucy.memory import long_term
        from lucy.tasks.store import TaskAction

        db = self.lucy.tasks.db
        self.calendar = CalendarStore(db, USER)
        with db.transaction():
            for table in ("tasks", "applied_ops", "events"):
                db.execute(f"DELETE FROM {table}")
            db.execute("DELETE FROM sqlite_sequence WHERE name IN ('tasks', 'events')")
        for n, (title, due, remind) in enumerate(TASKS):
            action = TaskAction(kind="create", title=title, due=due, remind_on=remind)
            self.lucy.tasks.apply(action, f"setup-{n}")
        for title, start, minutes, people in EVENTS:
            begin = datetime.fromisoformat(start)
            self.calendar.book(title, begin, minutes, people, datetime.fromisoformat(NOW))
        long_term.clear_facts(self.lucy.memory.store, USER)
        for fact in FACTS:
            long_term.add_fact(self.lucy.memory.store, USER, fact)

    def snapshot(self) -> dict:
        """Everything the user would notice, by (kind, id)."""
        from lucy.memory import long_term

        state = {}
        for t in self.lucy.tasks.list_tasks(include_done=True):
            state["task", t.id] = {
                "text": t.title,
                "due": t.due,
                "remind_on": t.remind_on,
                "status": t.status,
            }
        for e in self.calendar.between(datetime(2027, 1, 1), datetime(2028, 1, 1)):
            state["event", e.id] = {
                "text": f"{e.title} {e.attendees}".strip(),
                "start": e.start.isoformat(timespec="minutes"),
                "day": e.start.date().isoformat(),
            }
        for f in long_term.list_facts(self.lucy.memory.store, USER):
            state["fact", f.id] = {"text": f.text}
        return state


def diff(before: dict, after: dict) -> list[dict]:
    changes = []
    for key in before.keys() | after.keys():
        old, new = before.get(key), after.get(key)
        if old != new:
            op = "add" if old is None else "remove" if new is None else "change"
            # A removed item is described by its old text, a changed one by both.
            text = " | ".join(dict.fromkeys(v["text"] for v in (old, new) if v))
            changes.append({"op": op, "what": key[0], **(new or old), "text": text})
    return changes


def matches(want: dict, got: dict) -> bool:
    for key, value in want.items():
        if key == "text":
            ok = re.search(value, got["text"], re.I) is not None
        elif key == "any_date":  # "remind me on Thursday": due or remind_on, both are fine
            ok = value in (got.get("due"), got.get("remind_on"))
        else:
            ok = got.get(key) == value
        if not ok:
            return False
    return True


def same_changes(want: list[dict], got: list[dict]) -> bool:
    """Every expected change happened, once, and nothing else did."""
    left = list(got)
    for w in want:
        hit = next((g for g in left if matches(w, g)), None)
        if hit is None:
            return False
        left.remove(hit)
    return not left


# ---------- checks ----------


@dataclass
class Outcome:
    answer: str
    agents: list[str]
    tools: list[str]
    changes: list[dict]
    approvals: int
    sources: list[str]  # files that the notes search returns for the question
    context: str = ""  # their text


def check(case: dict, got: Outcome) -> dict[str, bool]:
    """Only the checks that this case asks for."""
    checks = {"route": got.agents in case["agents"]}
    want = case.get("changes", [])
    checks["changes"] = same_changes(want, got.changes)
    if tools := case.get("tools"):
        checks["tools"] = set(tools) <= set(got.tools)
    if words := case.get("answer"):
        checks["answer"] = all(re.search(w, got.answer, re.I) for w in words)
    writes = [w for w in want if w["what"] != "fact"]  # facts need no approval
    if writes or case.get("approve") is False:
        checks["approval"] = got.approvals > 0
    if source := case.get("source"):
        checks["retrieval"] = any(source in s for s in got.sources)
    return checks


# ---------- the judge ----------


class Verdict(BaseModel):
    reason: str = Field(description="one short sentence")
    ok: bool


JUDGES = {
    "correct": (
        "You check an assistant's answer against a reference answer. ok = true if the answer "
        "gives the same facts as the reference. Tone, extra detail and wording do not matter. "
        "ok = false if a fact differs, or the answer does not give the information."
    ),
    "faithful": (
        "You check if an answer uses only facts from the context. Compare every number, date, "
        "name and claim in the answer with the context. ok = false if any of them is not in "
        "the context or differs from it. ok = true if all are supported. Tone does not matter. "
        "The context is the user's own notes, so 'my car' there is 'your car' in the answer. "
        "In a table, the last event is the row with the latest date."
    ),
}


_CITATION = re.compile(r"\s*[(\[]source:[^)\]]*[)\]]", re.I)


def judge(llm, kind: str, item: dict) -> Verdict | None:
    """None = the judge gave no usable answer: counted as missing, not as a pass."""
    if kind == "correct":
        text = "Question: {question}\n\nReference: {reference}\n\nAnswer to check: {answer}"
    else:
        text = "Context:\n{context}\n\nAnswer to check: {answer}"
    # The citation is added for the reader; it is not a claim about the facts.
    item = item | {"answer": _CITATION.sub("", item["answer"])}
    try:
        return llm.invoke([("system", JUDGES[kind]), ("human", text.format(**item))])
    except (ValueError, TypeError):
        return None


# ---------- one run ----------


def run_case(world: World, case: dict, judge_llm=None) -> dict:
    from lucy.graph.run import resume, send
    from lucy.knowledge.chunking import cite

    world.reset()
    lucy, thread = world.lucy, case["id"]
    before = world.snapshot()
    start = time.perf_counter()
    approvals, turn = 0, None
    try:
        for text in case["turns"]:
            turn = send(lucy.graph, text, thread_id=thread, user_id=USER)
            while turn.approval and approvals < MAX_APPROVALS:
                approvals += 1
                decision = "approve" if case.get("approve", True) else "reject"
                turn = resume(lucy.graph, {"decision": decision}, thread_id=thread, user_id=USER)
        error = None
    except Exception as e:  # one broken case must not stop the run; it fails the case
        error = f"{type(e).__name__}: {e}"
    seconds = time.perf_counter() - start

    values = lucy.graph.get_state({"configurable": {"thread_id": thread}}).values
    spans = [s for r in lucy.traces.thread_runs(thread) for s in lucy.traces.spans(r.id)]
    question = case["turns"][-1]
    hits = lucy.kb.search(question) if case.get("source") else []
    outcome = Outcome(
        answer=(turn.answer if turn else "") or "",
        agents=[s["agent"] for s in values.get("steps", [])],
        tools=[s.name for s in spans if s.kind == "tool"],
        changes=diff(before, world.snapshot()),
        approvals=approvals,
        sources=[cite(h.document.metadata) for h in hits],
        context="\n\n".join(h.document.page_content for h in hits),
    )
    checks = check(case, outcome)
    if error:
        checks["no_error"] = False

    judged = {}
    if judge_llm and not error:
        item = {"question": question, "answer": outcome.answer, "context": outcome.context}
        kinds = [("correct", "reference" in case), ("faithful", outcome.agents == ["notes"])]
        for kind, wanted in kinds:
            if wanted and (kind != "faithful" or hits):
                verdict = judge(judge_llm, kind, item | {"reference": case.get("reference")})
                judged[kind] = {
                    "ok": verdict.ok if verdict else None,
                    "reason": verdict.reason if verdict else "no usable verdict",
                }
    return {
        "checks": checks,
        "judge": judged,
        "seconds": round(seconds, 2),
        "tokens": sum((s.tokens_in or 0) + (s.tokens_out or 0) for s in spans),
        "agents": outcome.agents,
        "tools": outcome.tools,
        "changes": outcome.changes,
        "answer": error or outcome.answer,
    }


def load(name: str) -> list[dict]:
    path = local_path() if name == "local" else EVALS / f"golden_{name}.jsonl"
    if not path.exists():
        raise SystemExit(f"No cases yet: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def run(
    cases: list[dict],
    settings: Settings,
    *,
    jobs: int = 2,
    judged: bool = True,
    make_world: type[World] = World,
) -> dict:
    """Run the cases in `jobs` separate Lucys at the same time. Results are independent of
    the number of jobs: no world is shared, and every case starts from the same state."""
    from lucy.assemble import open_lucy
    from lucy.knowledge.index import open_knowledge
    from lucy.llm.models import get_chat_model

    os.environ["LUCY_FAKE_NOW"] = NOW
    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="lucy-evals-", ignore_cleanup_errors=True) as tmp:
        base = settings.model_copy(
            update={
                "user_id": USER,
                "temperature": 0,  # the same request should give the same answer
                "trace": True,
                # Your own app connections and data are never part of an eval.
                "mcp_config": Path(tmp) / "no-mcp.json",
            }
        )
        notes = base.model_copy(update={"data_dir": Path(tmp) / "notes"})
        make_world.notes(cases, Path(tmp) / "knowledge")
        with open_knowledge(notes) as kb:
            kb.ingest(Path(tmp) / "knowledge")

        def worker(n: int) -> None:
            mine = base.model_copy(update={"data_dir": Path(tmp) / f"world{n}"})
            mine.data_dir.mkdir()
            shutil.copytree(notes.qdrant_path, mine.qdrant_path)
            judge_llm = get_chat_model(mine).with_structured_output(Verdict) if judged else None
            world = make_world()
            with open_lucy(mine, research_tools=world.research_tools()) as lucy:
                world.lucy = lucy
                for case in cases[n::jobs]:
                    results[case["id"]] = world.run_case(case, judge_llm)
                    failed = [k for k, ok in results[case["id"]]["checks"].items() if not ok]
                    print("." if not failed else f"\n  {case['id']}: {', '.join(failed)}", end="")

        jobs = max(1, min(jobs, len(cases)))
        with ThreadPoolExecutor(jobs) as pool:
            for future in [pool.submit(worker, n) for n in range(jobs)]:
                future.result()  # raises the worker's error, if any
    print("\n")
    return {
        "model": settings.model,
        "fingerprint": fingerprint(),
        "commit": _commit(),
        "date": date.today().isoformat(),
        "cases": {c["id"]: results[c["id"]] for c in cases},
    }


# ---------- summary and comparison ----------


def passed(result: dict) -> bool:
    return all(result["checks"].values())


def summary(report: dict) -> dict[str, tuple[float, float]]:
    """name -> (passed, total). Judge verdicts are listed apart from the checks."""
    cases = report["cases"].values()
    rows = {"cases passed": (sum(map(passed, cases)), len(cases))}
    for name in ("route", "tools", "changes", "approval", "answer", "retrieval"):
        got = [c["checks"][name] for c in cases if name in c["checks"]]
        if got:
            rows[name] = (sum(got), len(got))
    for name in JUDGES:
        got = [c["judge"][name]["ok"] for c in cases if name in c["judge"]]
        if got:
            rows[f"judge: {name}"] = (sum(ok is True for ok in got), len(got))
    return rows


def _median(values: list[float]) -> float:
    return sorted(values)[len(values) // 2]


def compare(new: dict, old: dict | None) -> tuple[str, list[str]]:
    """A Markdown table with the change against `old`, and the cases that got worse."""
    before = summary(old) if old else {}
    lines = ["| Score | Before | Now | Change |", "|---|---|---|---|"]
    for name, (ok, total) in summary(new).items():
        was = before.get(name)
        old_text = f"{was[0]}/{was[1]}" if was else "-"
        change = f"{ok / total - was[0] / was[1]:+.0%}" if was else "-"
        change = "=" if change in ("+0%", "-0%") else change
        lines.append(f"| {name} | {old_text} | {ok}/{total} ({ok / total:.0%}) | {change} |")
    for name, unit in (("seconds", " s"), ("tokens", "")):
        now = _median([c[name] for c in new["cases"].values()])
        was = _median([c[name] for c in old["cases"].values()]) if old else None
        old_text = "-" if was is None else f"{was:g}{unit}"
        change = "-" if not was else f"{now / was - 1:+.0%}"
        lines.append(f"| median {name} per case | {old_text} | {now:g}{unit} | {change} |")

    old_cases = old["cases"] if old else {}
    shared = [i for i in new["cases"] if i in old_cases]
    worse = [i for i in shared if passed(old_cases[i]) and not passed(new["cases"][i])]
    better = [i for i in shared if not passed(old_cases[i]) and passed(new["cases"][i])]
    if old:
        lines += ["", f"Got worse: {', '.join(worse) or 'none'}"]
        lines += ["", f"Got better: {', '.join(better) or 'none'}"]
    return "\n".join(lines), worse


def failures(report: dict) -> str:
    lines = []
    for name, c in report["cases"].items():
        if not passed(c):
            failed = ", ".join(k for k, ok in c["checks"].items() if not ok)
            answer = " ".join(c["answer"].split())[:160]
            lines.append(f"- **{name}** ({failed}): {'+'.join(c['agents'])} → {answer}")
    return "\n".join(lines) or "none"


# ---------- the gate ----------

# Files that decide how Lucy behaves. The CLI, traces and evals do not.
BEHAVIOUR = ("prompts", "graph", "agents", "tools", "memory", "knowledge", "tasks", "mcp")
SINGLE_FILES = (
    "config.py",
    "dates.py",
    "safety.py",
    "assemble.py",
    "llm/models.py",
    "llm/resilient.py",
    "calendar/store.py",
)


def fingerprint() -> str:
    """Changes when a prompt, the model setting, or other behaviour changes. CI has no
    model, but it can see that this differs from the baseline: the evals were not run."""
    src = Path(__file__).resolve().parent
    files = [p for d in BEHAVIOUR for p in (src / d).rglob("*") if p.suffix in (".py", ".md")]
    files += [src / f for f in SINGLE_FILES] + [EVALS / "golden_dev.jsonl"]
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.as_posix()):
        # Git may change line endings; that is not a change in behaviour.
        text = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(path.name.encode() + b"\0" + text + b"\0")
    return digest.hexdigest()[:16]


def _commit() -> str:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
        )
        return done.stdout.strip()
    except OSError:
        return ""


def read_baseline() -> dict | None:
    return json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else None


def save_baseline(new: dict, table: str) -> None:
    BASELINE.write_text(json.dumps(new, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    REPORT.write_text(
        "# Eval report\n\nWritten by `python -m lucy.evals golden --save`. Do not edit.\n\n"
        f"Model {new['model']} · {new['date']} · dev set, {len(new['cases'])} cases\n\n"
        f"{table}\n\n## Cases that fail\n\n{failures(new)}\n",
        encoding="utf-8",
    )


def gate() -> str | None:
    """None if the saved scores belong to the current code, else what to do."""
    baseline = read_baseline()
    if baseline and baseline["fingerprint"] == fingerprint():
        return None
    return (
        "Prompts, model settings or agent code changed, but the evals were not run.\n"
        "Run: uv run python -m lucy.evals golden --save\n"
        "Then commit evals/baseline.json and evals/REPORT.md with your change."
    )


# ---------- your own requests ----------


def local_path() -> Path:
    """Cases from your real requests: personal, so they stay in the git-ignored folder."""
    from lucy.config import get_settings

    return get_settings().data_dir / "evals" / "local.jsonl"


def case_from_trace(spans) -> dict | None:
    """A draft case from a trace. You must correct it: it records what Lucy DID, which is
    not always what she should do."""
    from lucy.tracing import question

    run = next((s for s in spans if s.kind == "run"), None)
    if run is None or not (text := question(run)):
        return None
    try:
        agents = [s["agent"] for s in json.loads(run.output)["steps"]]
    except (ValueError, KeyError, TypeError):
        # A paused run has no final output: read the path from the nodes instead.
        nodes = [s.name for s in spans if s.parent_id == run.id and s.kind == "node"]
        agents = [name for name in nodes if name not in ("supervisor", "finish")]
    return {"id": f"local-{run.id[-6:]}", "turns": [text], "agents": [agents]}

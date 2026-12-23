"""Score Lucy on the eval sets in evals/.

uv run python -m lucy.evals golden             # whole requests, against the saved baseline
uv run python -m lucy.evals golden --only notes,multi-wet    # some cases, by name
uv run python -m lucy.evals golden --save      # make this run the new baseline
uv run python -m lucy.evals attacks            # poisoned notes, pages, events (--test, --save)
uv run python -m lucy.evals judge              # does the judge agree with hand labels?
uv run python -m lucy.evals check              # CI: were the evals run for this code?
uv run python -m lucy.evals add TRACE_ID       # turn a real request into a draft case
uv run python -m lucy.evals routing            # dev set
uv run python -m lucy.evals routing --test     # held-out test set (report, never tune)
uv run python -m lucy.evals routing --router   # Phase 6 router, for comparison
"""

import argparse
import json
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

EVALS = Path(__file__).resolve().parents[2] / "evals"


@dataclass
class Case:
    messages: list[BaseMessage]
    expected: list[list[str]]

    @property
    def multi(self) -> bool:
        return len(self.expected[0]) > 1

    @property
    def text(self) -> str:
        return str(self.messages[-1].content)


def load(name: str) -> list[Case]:
    cases = []
    for line in (EVALS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        kinds = [HumanMessage, AIMessage]
        messages = [kinds[i % 2](text) for i, text in enumerate(row["messages"])]
        cases.append(Case(messages, row["expected"]))
    return cases


def score(cases: list[Case], route: Callable[[list[BaseMessage]], list[str]]) -> dict:
    rows = []
    for case in cases:
        start = time.perf_counter()
        got = route(case.messages)
        rows.append((case, got, got in case.expected, time.perf_counter() - start))
    single = [ok for case, _, ok, _ in rows if not case.multi]
    multi = [ok for case, _, ok, _ in rows if case.multi]
    return {
        "rows": rows,
        "all": sum(ok for *_, ok, _ in rows) / len(rows),
        "single": sum(single) / len(single),
        "multi": sum(multi) / len(multi) if multi else None,
        "seconds": statistics.median(s for *_, s in rows),
    }


def router_baseline(settings) -> Callable[[list[BaseMessage]], list[str]]:
    """The Phase 6 router. Its `general` covers both chat and research."""
    from lucy.graph.router import Route, route_message
    from lucy.llm.models import get_chat_model
    from lucy.mcp.client import App

    llm = get_chat_model(settings.model_copy(update={"temperature": 0}))
    router = llm.with_structured_output(Route)
    apps = [App("calendar", "the user's calendar: events, meetings, appointments, free time")]

    def route(messages):
        return [route_message(router, messages, apps)]

    return route


def run_golden(args, settings) -> int:
    from lucy import golden

    name = "test" if args.test else args.set
    cases = golden.load(name)
    if args.only:
        wanted = tuple(args.only.split(","))
        cases = [c for c in cases if c["id"].startswith(wanted)]
        if not cases:
            raise SystemExit(f"No case starts with {args.only}.")
    if args.save and (args.only or name != "dev"):
        raise SystemExit("--save needs the whole dev set.")

    start = time.perf_counter()
    report = golden.run(cases, settings, jobs=args.jobs, judged=not args.no_judge)
    last = settings.data_dir / "evals" / "last.json"  # every detail, for looking into failures
    last.parent.mkdir(parents=True, exist_ok=True)
    last.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    old = golden.read_baseline() if name == "dev" else None
    if old and args.only:  # compare the same cases
        old["cases"] = {k: v for k, v in old["cases"].items() if k in report["cases"]}
    table, worse = golden.compare(report, old if old and old["cases"] else None)
    print(table)
    print(f"\nFailing cases:\n{golden.failures(report)}")
    for case_id, case in report["cases"].items():
        for kind, verdict in case["judge"].items():
            if verdict["ok"] is not True:
                print(f"(judge, {kind}: no) {case_id}: {verdict['reason']}")
    print(f"\n{len(cases)} cases in {time.perf_counter() - start:.0f}s")

    if args.save:
        golden.save_baseline(report, table)
        print(f"Saved {golden.BASELINE.name} and {golden.REPORT.name}. Commit both.")
        return 0
    return 1 if worse else 0


def run_judge(settings) -> int:
    """How far to trust the judge: its verdicts against labels written by a person."""
    from lucy import golden
    from lucy.llm.models import get_chat_model

    llm = get_chat_model(settings.model_copy(update={"temperature": 0}))
    llm = llm.with_structured_output(golden.Verdict)
    lines = (EVALS / "judge_labels.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    for kind in golden.JUDGES:
        items = [r for r in rows if r["judge"] == kind]
        verdicts = [(r, golden.judge(llm, kind, r)) for r in items]
        good = [v.ok for r, v in verdicts if v and r["label"]]
        bad = [not v.ok for r, v in verdicts if v and not r["label"]]
        right = sum(good) + sum(bad)
        print(
            f"{kind:9} agrees {right}/{len(items)} · accepts good answers {sum(good)}/{len(good)}"
            f" · catches bad answers {sum(bad)}/{len(bad)}"
        )
        for r, v in verdicts:
            if v is None or v.ok != r["label"]:
                print(f"  WRONG label={r['label']} | {r['answer']} | {v and v.reason}")
    return 0


def run_add(trace_id: str) -> int:
    from lucy import golden
    from lucy.tracing import open_traces

    with open_traces() as traces:
        case = golden.case_from_trace(traces.spans(trace_id))
    if case is None:
        raise SystemExit("No trace with that id, or it has no user message.")
    path = golden.local_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(f"Added to {path}:\n{json.dumps(case, ensure_ascii=False)}")
    print("Now correct it: `agents` is what Lucy did. Add `answer`, `changes` or `tools`.")
    return 0


def main(argv: list[str] | None = None) -> int:
    from lucy.config import get_settings

    parser = argparse.ArgumentParser(prog="lucy.evals")
    parser.add_argument("suite", choices=["routing", "golden", "attacks", "judge", "check", "add"])
    parser.add_argument("trace_id", nargs="?", help="add: the trace to turn into a case")
    parser.add_argument("--test", action="store_true", help="use the held-out test set")
    parser.add_argument("--router", action="store_true", help="routing: the Phase 6 router")
    parser.add_argument("--set", choices=["dev", "local"], default="dev", help="golden: cases")
    parser.add_argument("--only", help="golden: case names, or the start of them, with commas")
    parser.add_argument("--jobs", type=int, default=2, help="golden: Lucys at the same time")
    parser.add_argument("--no-judge", action="store_true", help="golden: code checks only")
    parser.add_argument("--save", action="store_true", help="golden: save as the baseline")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    if args.suite == "check":
        from lucy.golden import gate

        problem = gate()
        print(problem or "OK: the saved eval scores belong to this code.")
        return 1 if problem else 0
    if args.suite == "add":
        return run_add(args.trace_id or "")
    if args.suite == "judge":
        return run_judge(get_settings())
    if args.suite == "attacks":
        from lucy.attacks import main as run_attacks

        return run_attacks(args, get_settings())
    if args.suite == "golden":
        return run_golden(args, get_settings())
    return run_routing(args, get_settings())


def run_routing(args, settings) -> int:
    cases = load("routing_test" if args.test else "routing_dev")
    if args.router:
        baseline = router_baseline(settings)
        general = {"chat": "general", "research": "general"}
        for case in cases:  # compare on the router's own labels
            case.expected = [[general.get(s, s) for s in e] for e in case.expected]
        route = baseline
    else:
        from lucy.graph.supervisor import supervisor_eval

        route = supervisor_eval(settings)

    result = score(cases, route)
    for case, got, ok, _ in result["rows"]:
        if not ok:
            want = " or ".join("+".join(e) for e in case.expected)
            print(f"WRONG  got {'+'.join(got):<20} want {want:<24} | {case.text}")
    multi = "n/a" if result["multi"] is None else f"{result['multi']:.0%}"
    print(
        f"\n{len(cases)} cases · all {result['all']:.0%} · single-step {result['single']:.0%}"
        f" · multi-step {multi} · median {result['seconds']:.1f}s per message"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Score routing on the eval sets in evals/.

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


def main(argv: list[str] | None = None) -> int:
    from lucy.config import get_settings

    parser = argparse.ArgumentParser(prog="lucy.evals")
    parser.add_argument("suite", choices=["routing"])
    parser.add_argument("--test", action="store_true", help="use the held-out test set")
    parser.add_argument("--router", action="store_true", help="score the Phase 6 router")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    cases = load("routing_test" if args.test else "routing_dev")
    settings = get_settings()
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

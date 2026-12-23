"""Phase 8: traces, with fake models (no Ollama)."""

import time

import pytest
from langchain_core.messages import AIMessage
from test_apps import Rig, call

from lucy.config import Settings
from lucy.golden import case_from_trace
from lucy.graph.run import resume, send
from lucy.memory.storage import open_memory
from lucy.tasks.store import open_tasks
from lucy.tracing import MAX_CHARS, _text, format_tree, open_traces, question, tree


@pytest.fixture
def traced(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path, user_id="tester")
    with (
        open_memory(settings) as memory,
        open_tasks(settings) as tasks,
        open_traces(settings) as traces,
    ):
        rig = Rig(
            *(settings, memory, tasks),
            call("cal_find", day="Thursday"),
            call("cal_book", "2", date="2026-12-24"),
            AIMessage("Booked."),
        )
        rig.graph = rig.graph.with_config(callbacks=[traces.tracer])
        yield rig, traces


def test_trace_shows_the_steps_and_the_pause(traced):
    rig, traces = traced
    rig.ask("Find a slot Thursday and book it")
    rig.answer("approve")
    after, first = traces.runs()  # newest first: the approval starts a second trace
    assert (first.status, after.status) == ("paused", "ok")
    assert question(first) == "Find a slot Thursday and book it" and question(after) == ""

    spans = traces.spans(first.id[-12:])  # the end of the id is enough
    assert [s.name for s in spans if s.kind == "tool"] == ["cal_find"]
    assert [s.name for s in traces.spans(after.id) if s.kind == "tool"] == ["cal_book"]
    assert "2026-12-24" in next(s for s in traces.spans(after.id) if s.kind == "tool").input
    names = [s.name for s in spans if s.kind == "node"]
    assert names.count("apps") == 1  # a specialist inside its node is one step, not two
    assert not any("." in n for n in names)
    assert all(s.status != "running" for s in spans)

    text = format_tree(tree(spans))
    assert text.startswith("run ") and "[PAUSED]" in text and "    " in text
    assert not traces.tracer.open and not traces.tracer.clock and not traces.tracer.names


def test_failed_step_is_recorded(traced):
    rig, traces = traced
    rig.model.replies.clear()  # the model breaks
    with pytest.raises(IndexError):
        rig.ask("book")
    [run] = traces.runs()
    assert run.status == "error"
    assert "IndexError" in next(s for s in traces.spans(run.id) if s.kind == "llm").output
    assert next(r for r in traces.stats() if r["kind"] == "llm")["errors"] == 1


def test_a_broken_tracer_does_not_break_lucy(traced):
    rig, traces = traced
    traces.conn.close()
    assert rig.ask("Find a slot Thursday and book it").approval


def test_traces_can_be_deleted(traced):
    rig, traces = traced
    send(rig.graph, "book Thursday", thread_id="secret", user_id="tester")
    resume(rig.graph, {"decision": "approve"}, thread_id="secret", user_id="tester")
    assert len(traces.thread_runs("secret")) == 2
    traces.delete_thread("other")
    assert len(traces.runs()) == 2
    traces.delete_thread("secret")
    assert traces.conn.execute("SELECT count(*) FROM spans").fetchone()[0] == 0


def test_old_traces_are_deleted_on_open(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path, trace_days=30)
    with open_traces(settings) as traces:
        for n, days in enumerate((1, 31)):
            traces.conn.execute(
                "INSERT INTO spans (id, trace_id, kind, name, started, status, input)"
                " VALUES (?, ?, 'run', 'x', ?, 'ok', '')",
                (f"id{n}", f"id{n}", time.time() - days * 86400),
            )
        traces.conn.commit()
    with open_traces(settings) as traces:
        assert [r.id for r in traces.runs()] == ["id0"]
        assert traces.clear() == 1


def test_long_text_is_cut():
    assert len(_text("x" * (MAX_CHARS * 2))) < MAX_CHARS + 20


def test_draft_case_from_a_trace(traced):
    rig, traces = traced
    rig.ask("Find a slot Thursday and book it")
    case = case_from_trace(traces.spans(traces.runs()[0].id))
    assert case["turns"] == ["Find a slot Thursday and book it"] and case["agents"] == [["apps"]]
    assert case_from_trace([]) is None

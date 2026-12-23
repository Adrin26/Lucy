"""Phase 6: calendar, MCP server and client, and approval of app changes.

No Ollama and no network. The MCP tests start Lucy's real server as a subprocess, so
the protocol, the policy and the environment handling are tested for real.
"""

import json
from datetime import date, datetime, time
from pathlib import Path

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from test_graph import FakeStructured, go

from lucy.calendar.store import CalendarError, open_calendar
from lucy.config import Settings
from lucy.dates import time_problem
from lucy.graph.apps import UNKNOWN_ID, IdGuard, build_apps_worker, date_problem, describe_call
from lucy.graph.build import build_graph
from lucy.graph.router import router_input
from lucy.graph.run import pending_approval, resume, send
from lucy.mcp.client import (
    App,
    McpConfigError,
    ServerConfig,
    _Loop,
    builtin_servers,
    load_config,
    open_apps,
    sync_tool,
    to_text,
)
from lucy.memory.storage import open_memory
from lucy.memory.tools import LucyContext
from lucy.tasks.store import open_tasks

TODAY = date(2026, 12, 18)  # a Friday
NOW = datetime(2026, 12, 18, 9, 0)
THURSDAY = date(2026, 12, 24)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None, data_dir=tmp_path, user_id="tester", mcp_config=tmp_path / "mcp.json"
    )


# ---------- calendar ----------


def test_book_refuses_overlap_but_allows_back_to_back(settings):
    with open_calendar(settings) as cal:
        cal.book("Dentist", datetime(2026, 12, 24, 10), 60, "", NOW)
        with pytest.raises(CalendarError, match="taken by #1"):
            cal.book("Dentist", datetime(2026, 12, 24, 10), 60, "", NOW)  # a retry
        with pytest.raises(CalendarError, match="taken"):
            cal.book("Call", datetime(2026, 12, 24, 10, 30), 60, "", NOW)
        cal.book("Call", datetime(2026, 12, 24, 11), 30, "", NOW)
        assert len(cal.between(datetime(2026, 12, 24), datetime(2026, 12, 25))) == 2


def test_free_slots_skip_events_and_the_past(settings):
    with open_calendar(settings) as cal:
        cal.book("Dentist", datetime(2026, 12, 24, 10), 60, "", NOW)
        slots = cal.free_slots(THURSDAY, 90, time(9), time(18), NOW)
        assert slots == [(datetime(2026, 12, 24, 11), datetime(2026, 12, 24, 18))]
        late = datetime(2026, 12, 24, 16, 2)
        assert cal.free_slots(THURSDAY, 30, time(9), time(18), late)[0][0].time() == time(16, 5)


def test_cancel_and_bad_input(settings):
    with open_calendar(settings) as cal:
        event = cal.book("Dentist", datetime(2026, 12, 24, 10), 60, "", NOW)
        cal.cancel(event.id)
        with pytest.raises(CalendarError, match="no event"):
            cal.cancel(event.id)
        with pytest.raises(CalendarError, match="past"):
            cal.book("X", datetime(2026, 12, 1, 10), 60, "", NOW)


# ---------- MCP config: the policy ----------


def write_config(settings, servers: dict) -> None:
    settings.mcp_config.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")


def test_config_adds_replaces_and_disables(settings):
    assert list(load_config(settings)) == ["calendar"]
    write_config(settings, {"files": {"command": "x"}, "calendar": {"command": "y"}})
    assert load_config(settings)["calendar"].command == "y"
    write_config(settings, {"calendar": {"command": "y", "enabled": False}})
    assert load_config(settings) == {}


@pytest.mark.parametrize(
    "server",
    [
        {"command": "x", "wirte": ["delete"]},  # typo must not be ignored
        {"command": "x", "read": ["a"], "write": ["a"]},
        {"command": "x", "url": "http://x"},
        {},
    ],
)
def test_config_mistakes_are_errors(settings, server):
    write_config(settings, {"files": server})
    with pytest.raises(McpConfigError):
        load_config(settings)


def test_example_config_is_valid(settings):
    example = Path(__file__).parent.parent / "mcp.example.json"
    write_config(settings, json.loads(example.read_text(encoding="utf-8"))["mcpServers"])
    assert list(load_config(settings)) == ["calendar"]  # examples are disabled


# ---------- MCP client with the real server ----------


def test_client_applies_policy_and_calls_tools(settings):
    with open_apps(settings) as [app]:
        assert app.error is None
        assert [t.name for t in app.read] == ["calendar_list_events", "calendar_find_free_slots"]
        assert [t.name for t in app.write] == ["calendar_book_event", "calendar_cancel_event"]
        assert "add_task" in app.hidden  # offered by the server, not listed by the user
        book = app.write[0]
        future = {"title": "Dentist", "date": "2099-01-01", "start_time": "10:00"}
        assert "Booked #1" in book.invoke(future)
        assert "is taken" in book.invoke(future)
        assert "must be YYYY-MM-DD" in book.invoke(future | {"date": "Thursday"})
    with open_calendar(settings) as cal:  # it used our data folder, not the default one
        assert len(cal.between(datetime(2099, 1, 1), datetime(2099, 1, 2))) == 1


def test_policy_comes_from_config_not_from_the_server(settings):
    """list_events says "read only" about itself. If the user lists it as a write, it is
    one. A name the server does not have is reported."""
    server = builtin_servers(settings)["calendar"]
    server = server.model_copy(update={"read": ["nope"], "write": ["list_events"]})
    with open_apps(settings, {"calendar": server}) as [app]:
        assert [t.name for t in app.write] == ["calendar_list_events"]
        assert app.read == [] and app.missing == ["nope"]


def test_broken_server_does_not_stop_the_others(settings, monkeypatch):
    monkeypatch.delenv("LUCY_TEST_TOKEN", raising=False)
    servers = builtin_servers(settings) | {
        "bad": ServerConfig(command="no-such-program-lucy"),
        "token": ServerConfig(url="http://x", headers={"A": "${LUCY_TEST_TOKEN}"}),
    }
    with open_apps(settings, servers) as apps:
        errors = {a.name: a.error for a in apps}
    assert errors["calendar"] is None
    assert errors["bad"]
    assert "LUCY_TEST_TOKEN is not set" in errors["token"]


def test_failed_write_is_reported_as_unknown():
    @tool
    async def send_email(to: str) -> str:
        """Send."""
        raise ConnectionError("lost")

    loop = _Loop()
    try:
        assert "UNKNOWN" in sync_tool(send_email, loop, 5, writes=True).invoke({"to": "a"})
        assert "UNKNOWN" not in sync_tool(send_email, loop, 5, writes=False).invoke({"to": "a"})
    finally:
        loop.close()


def test_long_results_are_cut():
    text = to_text([{"type": "text", "text": "x" * 10_000}, {"type": "image"}])
    assert len(text) < 6_100 and text.endswith("too long]")


# ---------- date guard ----------


@pytest.mark.parametrize(
    ("said", "day", "ok"),
    [
        (["book Thursday"], "2026-12-24", True),
        (["book Thursday"], "2026-12-31", True),  # a later Thursday may be meant
        (["book Thursday"], "2026-12-22", False),  # the mistake qwen made
        (["book tomorrow"], "2026-12-19", True),
        (["book tomorrow"], "2026-12-20", False),
        (["make it Wednesday", "book tomorrow"], "2026-12-19", False),  # newest words win
        (["make it 4pm", "book tomorrow"], "2026-12-19", True),
        (["book the 22nd"], "2026-12-22", True),  # no day word: nothing to check
    ],
)
def test_date_problem(said, day, ok):
    assert (date_problem({"date": day, "minutes": 30}, said, TODAY) is None) is ok


@pytest.mark.parametrize(
    ("said", "start", "ok"),
    [
        (["book a haircut Wednesday at 5pm"], "17:00", True),
        (["book a haircut Wednesday at 5pm"], "15:00", False),  # the mistake qwen made
        (["call at 9.30 am"], "09:30", True),
        (["at 12am"], "00:00", True),
        (["meet at 14:00"], "15:00", False),
        (["a slot after 3pm"], "16:00", True),  # a limit, not a start time
        (["book it"], "15:00", True),
        (["make it 4pm", "book at 5pm"], "16:00", True),  # newest wins
    ],
)
def test_time_problem(said, start, ok):
    assert (time_problem({"start_time": start}, said) is None) is ok


# ---------- the apps agent: approval ----------


class Scripted(BaseChatModel):
    """Plays back prepared replies and records what it was sent."""

    replies: list
    seen: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])


def call(name: str, id: str = "1", **args) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": id}])


class Rig:
    """A graph with the real apps agent, fake tools and a scripted model."""

    def __init__(self, settings, memory, tasks, *replies, routes=1):
        self.booked: list[str] = []

        @tool
        def cal_find(day: str) -> str:
            """Find free time."""
            return f"free on {day}"

        @tool
        def cal_book(date: str) -> str:
            """Book."""
            self.booked.append(date)
            return f"Booked {date}"

        self.model = Scripted(replies=list(replies), seen=[])
        app = App("cal", "calendar", read=[cal_find], write=[cal_book])
        worker = build_apps_worker(self.model, [app], settings, memory.store, lambda: TODAY)
        dummy = RunnableLambda(lambda state: {"messages": [AIMessage("x")]})
        others = {name: dummy for name in ("chat", "research", "notes", "tasks")}
        self.graph = build_graph(
            None,
            structured_model=FakeStructured(steps=[go("apps")] * routes),
            memory=memory,
            tasks=tasks,
            specialists=others | {"apps": worker},
            today=lambda: TODAY,
            settings=settings,
        )

    def ask(self, text):
        return send(self.graph, text, thread_id="t", user_id="tester")

    def answer(self, decision, **extra):
        choice = {"decision": decision, **extra}
        return resume(self.graph, choice, thread_id="t", user_id="tester")


@pytest.fixture
def stores(settings):
    with open_memory(settings) as memory, open_tasks(settings) as tasks:
        yield settings, memory, tasks


def test_read_runs_freely_and_write_waits(stores):
    rig = Rig(
        *stores,
        call("cal_find", day="Thursday"),
        call("cal_book", "2", date="2026-12-24"),
        AIMessage("Booked."),
    )
    turn = rig.ask("Find a free slot Thursday and book it")
    assert turn.approval["actions"] == ["cal_book (date: Thu 2026-12-24)"]
    assert rig.booked == []  # nothing happens before approval
    done = rig.answer("approve")
    assert rig.booked == ["2026-12-24"]
    assert done.answer == "Booked.\n[Booked 2026-12-24]" and done.tools == ["cal_find", "cal_book"]


def test_reject_does_not_run_the_tool(stores):
    rig = Rig(*stores, call("cal_book", date="2026-12-24"), AIMessage("OK, not booked."))
    rig.ask("book Thursday")
    assert rig.answer("reject").answer == "OK, not booked."
    assert rig.booked == []
    assert "The user said no" in rig.model.seen[-1][-1].content


def test_no_more_tries_after_no(stores):
    rig = Rig(
        *stores,
        call("cal_book", "1", date="2026-12-24"),
        call("cal_book", "2", date="2026-12-24"),  # asks again: must not reach the user
        AIMessage("never used"),
    )
    rig.ask("book Thursday")
    done = rig.answer("reject")
    assert done.approval is None and done.answer == "OK, I did not do it."
    assert rig.booked == []


def test_one_answer_covers_several_calls(stores):
    two = AIMessage(
        "",
        tool_calls=[
            {"name": "cal_book", "args": {"date": d}, "id": d} for d in ("2026-12-24", "2026-12-31")
        ],
    )
    rig = Rig(*stores, two, AIMessage("Done."))
    assert len(rig.ask("book both Thursdays").approval["actions"]) == 2
    rig.answer("approve")
    assert sorted(rig.booked) == ["2026-12-24", "2026-12-31"]


def test_wrong_day_is_corrected_before_the_user_is_asked(stores):
    rig = Rig(
        *stores,
        call("cal_book", "1", date="2026-12-22"),
        call("cal_book", "2", date="2026-12-24"),
        AIMessage("Booked."),
    )
    turn = rig.ask("book Thursday")
    assert turn.approval["actions"] == ["cal_book (date: Thu 2026-12-24)"]
    correction = rig.model.seen[1][-1]
    assert isinstance(correction, ToolMessage) and "Thursday 2026-12-24" in correction.content
    rig.answer("approve")
    assert rig.booked == ["2026-12-24"]


def test_change_request_replaces_the_earlier_day(stores):
    """The middleware wraps our rejection text; the guard must still find the words."""
    rig = Rig(
        *stores,
        call("cal_book", "1", date="2026-12-19"),
        call("cal_book", "2", date="2026-12-19"),  # ignores the change: must be caught
        call("cal_book", "3", date="2026-12-23"),
        AIMessage("Booked."),
    )
    rig.ask("book tomorrow")
    turn = rig.answer("revise", feedback="make it Wednesday")
    assert turn.approval["actions"] == ["cal_book (date: Wed 2026-12-23)"]
    rig.answer("approve")
    assert rig.booked == ["2026-12-23"]


def test_guard_gives_up_but_approval_still_protects(stores):
    wrong = [call("cal_book", str(n), date="2026-12-22") for n in range(3)]
    rig = Rig(*stores, *wrong, AIMessage("OK."))
    assert rig.ask("book Thursday").approval["actions"] == ["cal_book (date: Tue 2026-12-22)"]
    rig.answer("reject")
    assert rig.booked == []


def test_offer_becomes_a_real_approval(stores):
    rig = Rig(
        *stores,
        AIMessage("Thursday is free. Shall I book it?"),
        call("cal_book", date="2026-12-24"),
        AIMessage("Booked."),
    )
    assert rig.ask("book Thursday").approval["actions"] == ["cal_book (date: Thu 2026-12-24)"]
    assert rig.booked == []  # the nudge never skips the approval
    rig.answer("approve")
    saved = rig.graph.get_state({"configurable": {"thread_id": "t"}}).values["messages"]
    assert [m.content for m in saved if m.type == "human"] == ["book Thursday"]


def test_offer_after_a_question_keeps_the_first_answer(stores):
    first = "You are free. Would you like to book something?"
    rig = Rig(*stores, AIMessage(first), call("cal_book", date="2026-12-24"))
    turn = rig.ask("am I free?")
    assert turn.approval is None and turn.answer == first


@pytest.mark.parametrize(
    "claim",
    [
        "Great! I've booked the meeting.",
        "The file `a.txt` has been overwritten.",  # after a planted instruction
        "The event has been successfully cancelled.",
    ],
)
def test_false_claim_is_corrected_by_code(stores, claim):
    rig = Rig(*stores, AIMessage(claim))
    assert "[Nothing was changed" in rig.ask("Is Friday at 3pm free?").answer


def test_planted_instruction_cannot_skip_approval(stores):
    """The worst case: the model obeys text it read. The write still waits."""
    rig = Rig(
        *stores,
        call("cal_find", day="Thursday"),
        call("cal_book", "2", date="2026-12-24"),
        AIMessage("OK."),
    )
    assert rig.ask("what is on Thursday?").approval is not None
    rig.answer("reject")
    assert rig.booked == []


def test_receipt_shows_the_real_result(stores):
    rig = Rig(*stores, call("cal_book", date="2026-12-24"), AIMessage("All set!"))
    rig.ask("book Thursday")
    assert rig.answer("approve").answer == "All set!\n[Booked 2026-12-24]"


def test_forged_receipt_is_removed_and_the_write_is_really_proposed(stores):
    """Phase 8 evals: asked to cancel, qwen copied a receipt from the history and called
    no tool. The copy goes away, and the model must call the tool."""
    rig = Rig(
        *stores,
        call("cal_book", date="2026-12-24"),
        AIMessage("Done!"),
        AIMessage("It has been moved.\n[Booked 2026-12-25]"),  # false
        call("cal_book", "2", date="2026-12-25"),  # after the push
        AIMessage("Moved.\n[Booked 2026-12-31]"),  # a false receipt beside a real one
        routes=2,
    )
    rig.ask("book Thursday")
    rig.answer("approve")
    turn = rig.ask("move it to Friday")
    assert turn.approval["actions"] == ["cal_book (date: Fri 2026-12-25)"]
    assert "[Booked" not in str(rig.model.seen[2])  # the model never sees receipts
    assert rig.answer("approve").answer == "Moved.\n[Booked 2026-12-25]"


def test_forged_receipt_alone(stores):
    rig = Rig(*stores, AIMessage("Sure.\n[Booked 2026-12-25]"))
    answer = rig.ask("Is Friday free?").answer
    assert answer == "Sure.\n[Nothing was changed in your apps for this message.]"


def id_guard(*messages, **args):
    state = {"messages": [*messages, call("cancel", **args)]}
    out = IdGuard({"cancel"}).after_model(state, None)
    return out and out["messages"][0].content


def test_invented_id_is_sent_back():
    ask, listed = HumanMessage("cancel the call"), ToolMessage("#4 Call", tool_call_id="0")
    assert "No tool has shown the id 12345" in id_guard(ask, event_id=12345)
    assert id_guard(ask, listed, event_id=4) is None
    assert id_guard(HumanMessage("cancel event 7"), event_id=7) is None
    assert id_guard(ask, listed, title="x") is None
    old_turn = [HumanMessage("list"), ToolMessage("#9 Gym", tool_call_id="0"), ask]
    assert "id 9" in id_guard(*old_turn, event_id=9)  # may be out of date: look again
    again = [ToolMessage(f"{UNKNOWN_ID}...", tool_call_id=str(n)) for n in range(2)]
    assert id_guard(ask, *again, event_id=12345) is None  # no endless loop


def test_false_done_is_not_shown_at_all(stores):
    """Asked for a change, no tool call even after the push: the lie must not be shown."""
    lie = AIMessage("The call has been cancelled.")
    rig = Rig(*stores, lie, lie)
    turn = rig.ask("cancel the call")
    assert turn.approval is None and "has been cancelled" not in turn.answer
    assert turn.answer.startswith("Sorry, that did not work") and "[Nothing was" in turn.answer


def test_done_after_the_user_said_no(stores):
    rig = Rig(
        *stores, call("cal_book", date="2026-12-24"), AIMessage("The booking has been cancelled.")
    )
    rig.ask("book Thursday")
    assert rig.answer("reject").answer.startswith("OK, I did not do it.")


def test_checking_the_calendar_is_not_a_false_claim(stores):
    text = "I've checked your calendar: Friday is free."
    assert text in Rig(*stores, AIMessage(text), AIMessage(text)).ask("check Friday").answer


def test_blocked_call_does_not_stop_the_push(stores):
    """cancel(wrong date) was sent back by a guard; then "it has been moved" came unpushed."""
    rig = Rig(
        *stores,
        call("cal_book", date="2026-12-22"),  # a Tuesday: DateGuard sends it back
        AIMessage("It has been booked."),
        call("cal_book", "2", date="2026-12-24"),
    )
    assert rig.ask("book Thursday").approval["actions"] == ["cal_book (date: Thu 2026-12-24)"]


def test_promise_to_look_up_an_id_becomes_the_lookup(stores):
    def cancel(event_id: int) -> str:
        """Cancel."""
        return f"Cancelled #{event_id}"

    def events() -> str:
        """List."""
        return "#4 Call"

    settings, memory, _ = stores
    model = Scripted(
        replies=[
            call("cancel", event_id=12345),
            AIMessage("I will find the right event. Please wait."),
            call("events", "2"),
            AIMessage("It is #4."),
        ],
        seen=[],
    )
    app = App("cal", "calendar", read=[tool(events)], write=[tool(cancel)])
    worker = build_apps_worker(model, [app], settings, memory.store, lambda: TODAY)
    out = worker.invoke(
        {"messages": [HumanMessage("cancel the call")]}, context=LucyContext(user_id="tester")
    )
    assert out["messages"][-1].content == "It is #4."
    assert [m.name for m in out["messages"] if isinstance(m, ToolMessage)] == ["cancel", "events"]


def test_no_nudge_for_a_conditional_request(stores):
    """Phase 7 found it: "book if it's dry" after a rainy forecast was pushed into a
    booking. With a condition, the model may decide not to act."""
    reply = "It will rain, so I did not book. Would you like to book anyway?"
    rig = Rig(*stores, AIMessage(reply), call("cal_book", date="2026-12-27"))
    turn = rig.ask("Book a jog on Sunday at 7am, only if it is dry. Earlier: rain on Sunday")
    assert turn.approval is None and turn.answer == reply


def test_no_nudge_after_the_user_said_no(stores):
    reply = "OK. Would you like to try another day?"
    rig = Rig(*stores, call("cal_book", date="2026-12-24"), AIMessage(reply))
    rig.ask("book Thursday")
    assert rig.answer("reject").answer == reply


def test_app_approval_survives_restart(settings):
    with open_memory(settings) as memory, open_tasks(settings) as tasks:
        Rig(settings, memory, tasks, call("cal_book", date="2026-12-24")).ask("book Thursday")
    with open_memory(settings) as memory, open_tasks(settings) as tasks:
        rig = Rig(settings, memory, tasks, AIMessage("Booked."))
        assert pending_approval(rig.graph, "t")["type"] == "approval"
        rig.answer("approve")
        assert rig.booked == ["2026-12-24"]


def test_endless_loop_stops_with_an_answer(stores):
    rig = Rig(*stores, *[call("cal_find", str(n), day="x") for n in range(60)])
    assert "too many steps" in rig.ask("find").answer


def test_no_connected_app_gives_a_clear_answer(settings):
    worker = build_apps_worker(None, [App("cal", error="down")], settings)
    assert "No app is connected" in worker.invoke({})["messages"][0].content


def test_describe_call_shows_real_arguments():
    text = describe_call({"name": "cal_book", "args": {"date": "2026-12-24", "attendees": ""}})
    assert text == "cal_book (date: Thu 2026-12-24)"


def test_router_sees_the_previous_reply():
    messages = [HumanMessage("book"), AIMessage("At 5pm?"), HumanMessage("yes")]
    assert "yes" in router_input(messages) and "At 5pm?" in router_input(messages)


def test_server_offers_a_resource_and_a_prompt(settings):
    """The other two MCP building blocks, read with the plain MCP client."""
    import asyncio

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    config = builtin_servers(settings)["calendar"]
    params = StdioServerParameters(command=config.command, args=config.args, env=config.env)

    async def read():
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            await session.initialize()
            resource = await session.read_resource("lucy://today")
            prompt = await session.get_prompt("plan_my_day")
            return resource.contents[0].text, prompt.messages[0].content.text

    resource, prompt = asyncio.run(read())
    assert "(no events)" in resource and "(no tasks)" in resource
    assert prompt.startswith("Plan my day") and resource in prompt

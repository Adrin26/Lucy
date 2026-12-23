"""Phase 10: the briefing, the clock that starts it, and Telegram. No model, no internet."""

import json
import threading
import time
from datetime import datetime, timedelta

import httpx
import pytest
from langchain_core.messages import AIMessage
from test_api import Server, wait_for
from test_graph import CREATE, go, plan

from lucy.api.service import settings_for
from lucy.briefing import Inbox, Preferences, opening, tick, user_data, write_briefing
from lucy.db import open_db
from lucy.jobs import Jobs
from lucy.tasks.store import TaskAction
from lucy.telegram import Bot

NOW = datetime(2026, 12, 23, 7, 0)  # a Wednesday


@pytest.fixture
def clock(monkeypatch):
    def set_to(moment):
        monkeypatch.setenv("LUCY_FAKE_NOW", moment.isoformat())

    set_to(NOW)
    return set_to


class Model:
    def __init__(self, reply):
        self.reply, self.seen = reply, None

    def invoke(self, messages):
        self.seen = messages
        if isinstance(self.reply, Exception):
            raise self.reply
        return AIMessage(self.reply)


@pytest.fixture
def forecast(monkeypatch):
    def fake(city, days):
        return (
            f"Forecast for {city}, Malaysia:\n"
            "- Tue 2026-12-22: rain, 1-2°C, rain chance 99% (rain likely), rain 9 mm\n"
            "- Wed 2026-12-23: clear sky, 24-32°C, rain chance 5% (likely dry), rain 0 mm"
        )

    monkeypatch.setattr("lucy.briefing.fetch_forecast", fake)


def fill(settings, db, user="ana"):
    today = NOW.date()
    with user_data(settings_for(settings, user), db) as (calendar, tasks):
        calendar.book("Dentist", NOW.replace(hour=10), 30, "Dr Lim", NOW)
        calendar.book("Tomorrow's call", NOW + timedelta(days=1), 30, "", NOW)
        for n, (title, due, remind) in enumerate(
            [
                ("Pay rent", today - timedelta(days=2), today),
                ("Send report", today, today),
                ("Buy gift", today + timedelta(days=2), None),
                ("Road tax", today + timedelta(days=60), today),
                ("Far away", today + timedelta(days=9), None),
            ]
        ):
            tasks.apply(TaskAction(kind="create", title=title, due=due, remind_on=remind), str(n))


# ---------- the text ----------


def test_briefing_text(service_settings, clock, forecast):
    model = Model("A quiet day, so no excuses.")
    with open_db(service_settings) as db:
        fill(service_settings, db)
        mine = settings_for(service_settings, "ana")
        text = write_briefing(mine, Preferences(city="KL"), model, db)
    # The model gets no names: it once greeted the user with the name of a guest.
    assert model.seen[-1].content == "Events today: 1\nLate tasks: 1\nTasks due today: 1"
    assert text == (
        "Wednesday, 23 December\n\nA quiet day, so no excuses.\n\n"
        "Calendar\n- 10:00-10:30 Dentist with Dr Lim\n\n"
        "Late\n- Pay rent (Mon 21 Dec)\n\n"
        "Due today\n- Send report\n\n"
        "Reminders\n- Road tax (Sun 21 Feb)\n\n"
        "Coming up\n- Buy gift (Fri 25 Dec)\n\n"
        "Weather in KL\n- clear sky, 24-32°C, rain chance 5% (likely dry), rain 0 mm"
    )


@pytest.mark.parametrize(
    "reply",
    [ConnectionError(), "", "You have 3 meetings.", "One.\nTwo.", "long " * 60],
)
def test_bad_opening_is_left_out(reply):
    assert opening(Model(reply), "facts") == ""


def test_no_weather_service(service_settings, clock, monkeypatch):
    def offline(city, days):
        raise httpx.ConnectError("no internet")

    monkeypatch.setattr("lucy.briefing.fetch_forecast", offline)
    with open_db(service_settings) as db:
        mine = settings_for(service_settings, "ana")
        text = write_briefing(mine, Preferences(city="KL"), Model(ConnectionError()), db)
        none = write_briefing(mine, Preferences(city=""), Model(ConnectionError()), db)
    assert "Nothing planned" in text and "Not available now" in text and "Weather" not in none


# ---------- when ----------


class Watch:
    """The clock of the worker, without a worker."""

    def __init__(self, settings, db, clock, users=("ana",)):
        self.settings, self.db, self.clock, self.users = settings, db, clock, list(users)
        self.inbox, self.jobs = Inbox(db), Jobs(db)

    def at(self, hour, minute=0, day=0) -> int:
        """Tick at this time. Returns how many jobs there are now."""
        self.clock(NOW.replace(hour=hour, minute=minute) + timedelta(days=day))
        tick(
            self.users,
            self.inbox,
            self.jobs,
            lambda user: settings_for(self.settings, user),
            self.db,
        )
        return self.db.execute("SELECT COUNT(*) AS n FROM jobs").fetchone()["n"]

    def texts(self, user="ana"):
        return sorted(n["text"] for n in self.inbox.recent(user))


@pytest.fixture
def watch(service_settings, clock):
    with open_db(service_settings) as db:
        yield Watch(service_settings, db, clock)


def test_one_briefing_every_morning(watch):
    assert watch.at(7, 29) == 0
    assert watch.at(7, 30) == 1
    assert watch.at(7, 31) == 1  # not again
    assert watch.at(7, 30, day=1) == 2


def test_computer_was_off_in_the_morning(watch):
    assert watch.at(11, 45) == 0  # too late for a morning briefing
    assert watch.at(11, 0) == 1


def test_briefing_off_still_gives_task_reminders(watch, service_settings):
    fill(service_settings, watch.db)
    watch.inbox.set_preferences("ana", Preferences(briefing_time="", nudge_minutes=0))
    assert watch.at(7, 30) == 0 and watch.texts() == []
    watch.at(8)
    watch.at(9)
    assert watch.texts() == [f"Reminder: {t}" for t in ("Pay rent", "Road tax", "Send report")]


def test_nudge_before_an_event(watch, service_settings):
    fill(service_settings, watch.db)
    watch.at(9, 29)
    assert watch.texts() == []
    watch.at(9, 30)
    watch.at(9, 45)
    assert watch.texts() == ["10:00 Dentist with Dr Lim"]
    assert watch.texts("ben") == []


def test_one_users_problem_does_not_stop_the_others(watch):
    watch.users = ["ana", "ben"]
    watch.inbox.set_preferences("ana", Preferences(briefing_time="broken"))
    assert watch.at(8) == 1


# ---------- the service ----------


@pytest.fixture
def server(service_settings, monkeypatch, forecast):
    from fastapi.testclient import TestClient

    service_settings.telegram_token = None
    monkeypatch.setattr("lucy.api.service.get_chat_model", lambda s: Model("Well, well."))
    server = Server(service_settings)
    with TestClient(server.app, raise_server_exceptions=False) as client:
        server.client = client
        if server.service.worker is None:  # with Postgres and Qdrant only
            pytest.fail("the tests need the worker inside the service")
        yield server


def test_preferences(server):
    wanted = {"briefing_time": "", "city": "", "nudge_minutes": 0}
    assert server.call("GET", "/preferences").json()["briefing_time"] == "07:30"
    assert server.call("PUT", "/preferences", json=wanted).status_code == 204
    got = server.call("GET", "/preferences").json()
    assert got == wanted | {"telegram": {"available": False, "linked": False}}
    assert server.call("GET", "/preferences", user="ben").json()["briefing_time"] == "07:30"
    for bad in ("7:30", "24:00", "x"):
        r = server.call("PUT", "/preferences", json=wanted | {"briefing_time": bad})
        assert r.status_code == 422
    assert server.call("POST", "/telegram/code").status_code == 404


def test_briefing_now_and_today(server):
    server.call("PUT", "/preferences", json={"briefing_time": "", "city": "", "nudge_minutes": 0})
    for _ in range(2):  # one now, and another one now: both are written
        assert wait_for(server, server.call("POST", "/briefing").json()["job"]) == "sent"
    notices = server.call("GET", "/notices").json()
    assert [n["kind"] for n in notices] == ["briefing"] * 2
    assert "Well, well." in notices[0]["text"] and not notices[0]["seen"]
    server.call("POST", "/notices/seen")
    assert server.call("GET", "/notices").json()[0]["seen"]
    assert server.call("GET", "/notices", user="ben").json() == []


def test_today(server, clock):
    fill(server.settings, server.service.db)
    day = server.call("GET", "/today").json()
    assert day["now"] == "2026-12-23T07:00"
    assert [e["title"] for e in day["events"]] == ["Dentist"]
    assert day["events"][0]["start"] == "2026-12-23T10:00" and len(day["tasks"]) == 5
    assert server.call("GET", "/today", user="ben").json()["events"] == []


def test_calendar(server, clock):
    fill(server.settings, server.service.db)

    def titles(query, user="ana"):
        found = server.call("GET", f"/calendar?{query}", user=user).json()["events"]
        return [e["title"] for e in found]

    assert titles("start=2026-12-21") == ["Dentist", "Tomorrow's call"]
    assert titles("start=2026-12-24&days=1") == ["Tomorrow's call"]
    assert titles("start=2026-12-21", user="ben") == []
    for bad in ("", "start=x", "start=2026-12-21&days=32", "start=9999-12-31"):
        assert server.call("GET", f"/calendar?{bad}").status_code == 422


# ---------- Telegram ----------


class Telegram:
    """A fake Telegram server, and a user who writes to the bot."""

    def __init__(self, server):
        from pydantic import SecretStr

        server.settings.telegram_token = SecretStr("123:secret")
        self.server, self.sent, self.number, self.status = server, [], 0, 200
        self.new = threading.Event()
        transport = httpx.MockTransport(self.answer)
        self.bot = Bot(server.service, httpx.Client(transport=transport))

    def answer(self, request):
        method = request.url.path.split("/")[-1]
        if method == "sendMessage" and self.status == 200:
            self.sent.append(json.loads(request.content))
            # Telegram must never open a link from an answer by itself.
            assert self.sent[-1]["link_preview_options"] == {"is_disabled": True}
            self.new.set()
        return httpx.Response(self.status, json={"ok": True, "result": []})

    def _update(self, chat, kind="private", **content):
        self.number += 1
        self.new.clear()
        where = {"chat": {"id": chat, "type": kind}}
        if "data" in content:
            content = {"callback_query": {"id": "1", "message": where, **content}}
        else:
            content = {"message": where | content}
        self.bot.handle({"update_id": self.number} | content)

    def write(self, text, chat=7, **options) -> dict:
        self._update(chat, text=text, **options)
        assert self.new.wait(10)
        return self.sent[-1]

    def press(self, data, chat=7) -> dict:
        self._update(chat, data=data)
        assert self.new.wait(10)
        return self.sent[-1]

    def link(self, user="ana", chat=7):
        code = self.server.call("POST", "/telegram/code", user=user).json()["code"]
        return self.write(f"/start {code}", chat)


@pytest.fixture
def telegram(server):
    server.headers("ana")
    return Telegram(server)


def test_only_a_linked_chat_can_talk(telegram, server):
    assert "do not know this chat" in telegram.write("What is on my calendar?")["text"]
    assert "do not know this chat" in telegram.write("/start 1234567890")["text"]
    code = server.call("POST", "/telegram/code").json()["code"]
    assert "Hello ana" in telegram.write(f"/start {code}")["text"]
    assert "do not know" in telegram.write(f"/start {code}", chat=8)["text"]  # works once
    assert server.call("GET", "/preferences").json()["telegram"]["linked"]
    assert server.asked == []

    before = len(telegram.sent)
    telegram._update(7, kind="group", text="hello")
    assert len(telegram.sent) == before
    server.call("DELETE", "/telegram")
    assert "do not know this chat" in telegram.write("hello")["text"]


def test_guessing_codes_is_limited(telegram):
    for n in range(12):
        telegram._update(9, text=f"/start {n}")
    assert len(telegram.sent) == 10


def test_talk_and_approve(telegram, server):
    telegram.link()
    server.script(go("chat"), go("tasks"), plans=[plan(CREATE)])
    assert telegram.write("hello")["text"] == "chat answer"
    asked = telegram.write("add renew road tax")
    assert "Renew road tax" in asked["text"]
    [[yes, no]] = asked["reply_markup"]["inline_keyboard"]
    assert no["callback_data"].startswith("reject:") and len(yes["callback_data"]) <= 64
    assert "Added task" in telegram.press(yes["callback_data"])["text"]
    assert "nothing to approve" in telegram.press(yes["callback_data"])["text"]
    assert len(server.call("GET", "/tasks").json()) == 1


def test_text_during_an_approval_is_a_change(telegram, server):
    changed = CREATE.model_copy(update={"title": "Pay road tax"})
    telegram.link()
    server.script(go("tasks"), plans=[plan(CREATE), plan(changed)])
    telegram.write("add renew road tax")
    assert "Pay road tax" in telegram.write("call it pay road tax")["text"]


def test_notices_are_sent_once_and_again_after_a_problem(telegram, server):
    inbox = server.service.inbox
    inbox.add("ana", "old", "event", "before the link")
    time.sleep(0.05)  # the clock of Windows moves in steps of 16 ms
    telegram.link()
    inbox.add("ana", "a", "event", "10:00 Dentist")
    inbox.add("ben", "a", "event", "for ben")
    telegram.sent.clear()
    telegram.status = 500
    with pytest.raises(ConnectionError) as e:
        telegram.bot.send_notices()
    assert "secret" not in str(e.value)
    telegram.status = 200
    telegram.bot.send_notices()
    telegram.bot.send_notices()
    assert [(m["chat_id"], m["text"]) for m in telegram.sent] == [("7", "10:00 Dentist")]


def test_long_text_is_split(telegram):
    telegram.bot.say("7", "x" * 9000)
    assert [len(m["text"]) for m in telegram.sent] == [4000, 4000, 1000]

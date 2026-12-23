"""Phase 10: Lucy in Telegram (optional).

The bot asks Telegram for new messages (long polling), so your computer needs no public
address. Telegram can read these messages: the user links a chat on purpose, with a code.

Only one process may run the bot: Telegram gives the messages to one reader.
"""

import hashlib
import logging
import secrets
import threading
import time

import httpx

log = logging.getLogger("lucy.telegram")

SCHEMA = """
CREATE TABLE IF NOT EXISTS telegram_links (
    user_id TEXT PRIMARY KEY, chat TEXT NOT NULL UNIQUE, linked REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS telegram_codes (
    code TEXT PRIMARY KEY, user_id TEXT NOT NULL, ends REAL NOT NULL
);
"""
CODE_MINUTES = 10
POLL_SECONDS = 25
MAX_TEXT = 4000  # Telegram's limit is 4096
THREAD = "telegram"

HELP = (
    "I do not know this chat. Open Lucy in your browser, go to Settings, choose "
    "“Link Telegram”, and send me the code you get."
)


def _hash(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()


class Links:
    """Which Telegram chat belongs to which user."""

    def __init__(self, db):
        self.db = db
        db.create(SCHEMA)

    def new_code(self, user: str) -> str:
        code = secrets.token_hex(5)
        self.db.execute(
            "DELETE FROM telegram_codes WHERE user_id = ? OR ends < ?", (user, time.time())
        )
        self.db.execute(
            "INSERT INTO telegram_codes (code, user_id, ends) VALUES (?, ?, ?)",
            (_hash(code), user, time.time() + CODE_MINUTES * 60),
        )
        return code

    def link(self, code: str, chat: str) -> str | None:
        """The user of this code, now linked to the chat. A code works once."""
        with self.db.transaction("telegram"):
            row = self.db.execute(
                "SELECT user_id FROM telegram_codes WHERE code = ? AND ends > ?",
                (_hash(code.strip().lower()), time.time()),
            ).fetchone()
            if row is None:
                return None
            user = row["user_id"]
            self.db.execute("DELETE FROM telegram_codes WHERE user_id = ?", (user,))
            self.db.execute(
                "DELETE FROM telegram_links WHERE user_id = ? OR chat = ?", (user, chat)
            )
            self.db.execute(
                "INSERT INTO telegram_links (user_id, chat, linked) VALUES (?, ?, ?)",
                (user, chat, time.time()),
            )
        return user

    def unlink(self, user: str) -> None:
        self.db.execute("DELETE FROM telegram_links WHERE user_id = ?", (user,))

    def linked(self, user: str) -> bool:
        found = self.db.execute("SELECT 1 AS x FROM telegram_links WHERE user_id = ?", (user,))
        return found.fetchone() is not None

    def user_of(self, chat: str) -> str | None:
        row = self.db.execute(
            "SELECT user_id FROM telegram_links WHERE chat = ?", (chat,)
        ).fetchone()
        return row["user_id"] if row else None


class Bot:
    def __init__(self, service, client: httpx.Client | None = None):
        self.service, self.links = service, service.links
        token = service.settings.telegram_token.get_secret_value()
        self.client = client or httpx.Client(timeout=POLL_SECONDS + 10)
        self.url = f"https://api.telegram.org/bot{token}/"  # secret: never log this address
        self.offset = 0

    def api(self, method: str, **data):
        reply = self.client.post(self.url + method, json=data)
        if reply.status_code != 200:
            # Not raise_for_status(): its text contains the address, and so the token.
            raise ConnectionError(f"Telegram said {reply.status_code} to {method}")
        return reply.json()["result"]

    # ---------- the loop ----------

    def run(self, stop: threading.Event) -> None:
        # Notices have their own thread, so that they do not wait for the long poll.
        sender = threading.Thread(target=self._send_loop, args=(stop,), daemon=True)
        sender.start()
        while not stop.is_set():
            try:
                self.poll()
            except Exception as e:  # noqa: BLE001 - no internet: wait and go on
                log.warning("telegram problem", extra={"failed_with": type(e).__name__})
                stop.wait(5)
        sender.join(timeout=10)

    def _send_loop(self, stop: threading.Event) -> None:
        while not stop.wait(5):
            try:
                self.send_notices()
            except Exception as e:  # noqa: BLE001
                log.warning("notice not sent", extra={"failed_with": type(e).__name__})
                stop.wait(20)

    def poll(self) -> None:
        updates = self.api(
            "getUpdates",
            offset=self.offset,
            timeout=0 if self.service.stop.is_set() else POLL_SECONDS,
            allowed_updates=["message", "callback_query"],
        )
        for update in updates:
            self.offset = update["update_id"] + 1
            try:
                self.handle(update)
            except Exception as e:  # noqa: BLE001 - one bad message must not stop the bot
                log.error("message failed", extra={"failed_with": type(e).__name__})

    # ---------- from the user ----------

    def handle(self, update: dict) -> None:
        if button := update.get("callback_query"):
            self.api("answerCallbackQuery", callback_query_id=button["id"])
            message, text = button.get("message") or {}, None
        else:
            message = update.get("message") or {}
            text = (message.get("text") or "").strip()
        chat = message.get("chat") or {}
        if chat.get("type") != "private":  # in a group, others would read your calendar
            return
        chat_id = str(chat["id"])
        user = self.links.user_of(chat_id)
        if text is not None and (user is None or text.startswith("/start")):
            return self._welcome(chat_id, text)
        if user is None:
            return
        if text is None:
            decision, _, approval = button["data"].partition(":")
            body = {"id": approval, "decision": decision}
        elif not text:
            return self.say(chat_id, "I can only read text.")
        elif len(text) > MAX_TEXT:
            return self.say(chat_id, "That is too long for me.")
        elif waiting := self.service.read_thread(user, THREAD)["approval"]:
            # The same as in the terminal: any other text says what to change.
            body = {"id": waiting["id"], "decision": "revise", "feedback": text[:1000]}
        else:
            body = {"text": text}
        self._ask(chat_id, user, body, f"telegram-{update['update_id']}")

    def _welcome(self, chat: str, text: str) -> None:
        if self.service.limits.hit(f"telegram:{chat}", 10, 600):
            return  # somebody is guessing codes
        code = text.removeprefix("/start").strip()
        if code and (user := self.links.link(code, chat)):
            self.say(chat, f"Linked. Hello {user}, you can talk to me here now.")
        else:
            self.say(chat, HELP)

    def _ask(self, chat: str, user: str, body: dict, key: str) -> None:
        from lucy.api.service import Problem, Run

        run = Run(user, THREAD, body, key)
        try:
            self.service.begin(run)
        except Problem as e:
            return self.say(chat, e.message)
        self.api("sendChatAction", chat_id=chat, action="typing")
        # On a run thread, so that other users' messages are read meanwhile.
        self.service.pool.submit(self._answer, chat, run)

    def _answer(self, chat: str, run) -> None:
        reply = self.service.work(run)
        try:
            if "error" in reply:
                self.say(chat, reply["message"])
            elif approval := reply["approval"]:
                self._ask_approval(chat, approval)
            else:
                self.say(chat, reply["answer"])
        except Exception as e:  # noqa: BLE001 - the answer is saved in the conversation
            log.error("answer not sent", extra={"failed_with": type(e).__name__})

    # ---------- to the user ----------

    def say(self, chat: str, text: str, **more) -> None:
        text = text or "(no answer)"
        parts = [text[i : i + MAX_TEXT] for i in range(0, len(text), MAX_TEXT)]
        for n, part in enumerate(parts, 1):
            # No parse_mode: a "*" or "<" in a note must not change the message.
            # No preview: Telegram would open a link before anybody clicks it, and a link from
            # a poisoned note can have private data in its address.
            self.api(
                "sendMessage",
                chat_id=chat,
                text=part,
                link_preview_options={"is_disabled": True},
                **(more if n == len(parts) else {}),
            )

    def _ask_approval(self, chat: str, approval: dict) -> None:
        lines = "\n".join(f"• {a}" for a in approval["actions"])
        buttons = [
            {"text": "Approve", "callback_data": f"approve:{approval['id']}"},
            {"text": "Don't do it", "callback_data": f"reject:{approval['id']}"},
        ]
        self.say(
            chat,
            f"I would like to do this:\n{lines}\n\nOr write what to change.",
            reply_markup={"inline_keyboard": [buttons]},
        )

    def send_notices(self) -> None:
        """Marked after sending: a crash between the two sends it twice, never zero times."""
        rows = self.service.db.execute(
            "SELECT n.id, n.text, l.chat FROM notices n"
            " JOIN telegram_links l ON l.user_id = n.user_id"
            " WHERE n.sent = 0 AND n.created >= l.linked ORDER BY n.created LIMIT 20"
        )
        for row in rows:
            self.say(row["chat"], row["text"])
            self.service.db.execute("UPDATE notices SET sent = 1 WHERE id = ?", (row["id"],))


def start_bot(service) -> threading.Thread:
    bot = Bot(service)
    thread = threading.Thread(target=bot.run, args=(service.stop,), daemon=True, name="telegram")
    thread.start()
    return thread

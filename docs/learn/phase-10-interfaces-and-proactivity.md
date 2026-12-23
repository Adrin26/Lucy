# Phase 10: Interfaces and proactivity

Until now Lucy only answered. Now she has a screen, and she **starts things herself**: a
briefing every morning, and a reminder before each event.

## 1. Use it

Start the service as in Phase 9, then open <http://localhost:8400>.

- **Middle:** your day. Lucy's sentence first, then late tasks, today, and later. Click a circle
  to finish a task. You have 5 seconds to undo it.
- **Beside it:** today's calendar, drawn to scale. A long meeting looks long. The red line is now.
- **Right:** Lucy. When she wants to change something, a card shows every value. Choose Approve,
  Change or Don't do it.
- **Left:** a week of your calendar, all tasks, the notes that Lucy can read, and settings.

Why does a click on a circle need no approval? Approval is for changes that *the model* proposes,
because it can be wrong. A click is your own decision already.

New users get a briefing at 07:30 with the weather in Kuala Lumpur. In the terminal:
`uv run lucy briefing`.

## 2. How does Lucy start by herself?

A language model cannot wake up. It runs only when something calls it. So "proactive" means
ordinary code with a clock:

```
worker, every 20 seconds:
  for each user:  is it briefing time?   -> add a job
                  does an event start soon? -> add a notice
```

| Question | Answer |
|---|---|
| What if the worker restarts at 07:31? | The key `briefing 2026-12-23` exists once per user. No second one. |
| What if two workers run? | The same key. The database refuses the second. |
| What if the computer was off at 07:30? | It is sent later, until 11:30. After that, not at all. |
| What if an event moves? | The start time is in the key, so the new time gets a new reminder. |
| What if the model is down? | The briefing arrives without its opening sentence. |

## 3. Who writes the briefing?

| Part | Written by |
|---|---|
| Calendar, tasks, weather | code |
| One opening sentence | the model |

If you ask a question and the answer is strange, you notice. You read a briefing half asleep and
you trust it. So it needs a higher standard than a chat.

The first version gave the model the whole list. It opened with "a wet and wild affair, **Ali**".
Ali was a guest in a meeting, not the user. Now the model gets only counts ("Events today: 3").
**What a model does not get, it cannot mix up.** Code also drops the sentence if it has digits,
more than one line, or more than 200 characters.

## 4. The web page

There is no framework: `app.js` is what the browser runs. Four things are worth a look:

- **`run()`** sends a message with an `Idempotency-Key` and reads the stream of steps.
- **`finish()`** waits 5 seconds before it tells the server about a finished task. So Undo needs no
  code on the server.
- **`addSlip()`** shows every value that you approve. The keyboard focus stays in the text box,
  so that a stray Enter cannot approve anything.
- **`textContent`, never `innerHTML`.** A note or a web page could contain a script. As text it
  is harmless. The header `Content-Security-Policy` is a second wall: only our own files run.

**Why a cookie and not the token?** A script can read a token that JavaScript stores. It cannot
read an HttpOnly cookie. But browsers also send cookies when *another* site makes the request.
So the cookie is `SameSite=Strict`, and the API wants the header `X-Lucy-Web`, which another site
cannot add. A browser login lasts 7 days; a new password ends it.

## 5. Telegram (optional)

**Messages in Telegram pass through Telegram's servers.** Everything else stays with you.

1. In Telegram, write to @BotFather, send `/newbot`, and copy the token.
2. Put it in `.env` as `LUCY_TELEGRAM_TOKEN=...`. Do not share it: it controls the bot.
3. Start the bot:
   ```powershell
   docker compose --profile telegram up -d
   ```
4. In Lucy's settings, choose "Link Telegram" and send the code to your bot.

The code is what connects a chat to a user. Without it, anybody who finds the bot could read your
calendar. A code works once, for 10 minutes, and a chat has 10 tries. Groups are ignored.

The bot was tested against a fake Telegram, not the real one.

## 6. Not built

- **Emails in the briefing:** no mail account is connected. Add one in `mcp.json` first.
- **Voice:** Chrome sends your voice to Google, and a local model needs more graphics memory.
- **Notifications when the page is closed:** use Telegram for that.

## 7. Try it

1. In the settings, set the briefing to two minutes from now, and wait.
2. Stop Ollama and do it again with "Brief me". What is missing?
3. Add a note with the text `<script>alert(1)</script>` and ask Lucy about it.
4. Change `prompts/briefing.md` and run `uv run lucy briefing` a few times.

Next: Phase 11, security. Lucy now reads notes and web pages *and* acts by herself. That
combination is what attackers look for.

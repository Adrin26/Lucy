# 0013: A plain web page, a clock in the worker, optional Telegram (Phase 10)

**Date:** 2026-12-23 · **Status:** accepted

## Decision
- The web page is three files (`src/lucy/web`): HTML, CSS and JavaScript. The API serves them.
- The browser logs in with an HttpOnly cookie. The API accepts it only with our own header.
- The worker checks the clock every 20 seconds. Times come from a table of preferences.
- Code writes the facts of the briefing. The model writes one opening sentence, from counts only.
- What Lucy sends by herself is a row in `notices`, with a key that can exist once per user.
- Telegram is optional and off. The bot asks for messages (long polling).

## Why
- **Not Next.js, Chainlit or Open WebUI:** a second language, build step and server for one page. The
  ready-made ones do not know our approvals and calendar. The API is separate, so a bigger page
  can replace this one later.
- **Not cron or Celery beat:** the times are per user and can change in the settings. The
  worker and the jobs table exist already.
- **Facts by code:** nobody asked for the briefing, so nobody checks it. The evals show that the
  model sometimes reads the wrong day of a forecast.
- **Long polling, not a webhook:** a webhook needs a public address with HTTPS.

## Changed on the same day: the look
The first page put the conversation in the middle, in green and yellow. It looked bad and hid the
day. Three directions were drawn from real products (see [design/](../../design/suggestions.md)),
and the "Day planner" was chosen: tasks in the middle, calendar beside them, Lucy on the right. It
is still plain HTML, CSS and JavaScript. New routes: `/calendar`, `/tasks/{id}/done` and a list of
`/notes`. A tick on the page changes a task without an approval, because the user made it.

## Trade-offs
- The page asks for news every 30 seconds. Notifications work only while the page is open.
- A Telegram notice can arrive twice after a crash, but it is never lost.
- Telegram can read those messages. The user links the chat on purpose, with a code.
- No voice: the speech recognition of Chrome sends your voice to Google. A local Whisper would
  compete with the model for the 8 GB of the graphics card.
- No emails in the briefing: no mail account is connected.

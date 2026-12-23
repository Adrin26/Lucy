// The web page of Lucy. No build step and no framework: this file is what the browser runs.
// Every text from the server goes into the page as text (textContent), never as HTML.

const $ = (id) => document.getElementById(id);
const make = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

let thread = null; // the open conversation
let working = false;
const known = new Set(); // notices that were shown already
let firstNotices = true;
let today = ""; // the date on the server, for example 2026-12-23

// ---------- talking to the server ----------

class Problem extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

async function call(method, path, { json, body, headers = {} } = {}) {
  let reply;
  try {
    reply = await fetch(path, {
      method,
      headers: { "X-Lucy-Web": "1", ...(json ? { "Content-Type": "application/json" } : {}), ...headers },
      body: json ? JSON.stringify(json) : body,
    });
  } catch {
    throw new Problem(0, "Cannot reach Lucy. Check that the server is running.");
  }
  if (reply.ok) return reply;
  const data = await reply.json().catch(() => ({}));
  if (reply.status === 401 && path !== "/session") showLogin("Your login ended. Log in again.");
  throw new Problem(reply.status, data.message ?? "That did not work. Check what you typed.");
}
const get = async (path) => (await call("GET", path)).json();

// ---------- login ----------

function showLogin(why = "") {
  $("app").hidden = true;
  $("login").hidden = false;
  $("login-problem").textContent = why;
  $("settings").close();
  $("undo").hidden = true;
  $("login-form").username.focus();
}

$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.target;
  try {
    await call("POST", "/session", { body: new URLSearchParams(new FormData(form)) });
    form.reset();
    await start();
  } catch (e) {
    $("login-problem").textContent = e.message;
  }
});

$("logout").addEventListener("click", async () => {
  await call("DELETE", "/session");
  location.reload(); // nothing of this user stays in the page
});

// ---------- conversations ----------

async function showThreads() {
  const list = await get("/threads");
  $("threads").replaceChildren(...list.map((t) => {
    const open = make("button", { className: "open", textContent: t.title, title: t.title });
    if (t.name === thread) { open.setAttribute("aria-current", "true"); title(t.title); }
    open.addEventListener("click", () => { openThread(t.name); if (small.matches) view("chat"); });
    const remove = make("button", { className: "remove", textContent: "Delete" });
    remove.setAttribute("aria-label", `Delete conversation: ${t.title}`);
    remove.addEventListener("click", async () => {
      if (!confirm(`Delete “${t.title}”? This cannot be undone.`)) return;
      try {
        await call("DELETE", `/threads/${t.name}`);
        if (t.name === thread) newThread();
        await showThreads();
      } catch (e) { say(e.message, true); }
    });
    return make("li", {}, open, remove);
  }));
  return list;
}

const EXAMPLES = [
  "What do I have to do today?",
  "Find a free slot tomorrow and book 30 minutes for the gym",
  "Will it rain in KL this weekend?",
];

function newThread() {
  if (working) return;
  thread = `web-${Date.now().toString(36)}`;
  say("");
  title("Lucy");
  const examples = EXAMPLES.map((text) => {
    const button = make("button", { textContent: text });
    button.addEventListener("click", () => ask(text));
    return make("li", {}, button);
  });
  $("messages").replaceChildren(
    make("div", { className: "start" }, make("h2", { textContent: "What do you need?" }), make("ul", {}, ...examples)),
  );
  for (const b of $("threads").querySelectorAll("[aria-current]")) b.removeAttribute("aria-current");
}
const title = (text) => { $("chat-name").textContent = text; };

async function openThread(name) {
  if (working) return;
  try {
    const { messages, approval } = await get(`/threads/${name}`);
    thread = name;
    say("");
    $("messages").replaceChildren();
    for (const m of messages) addMessage(m.from, m.text);
    if (approval) addSlip(approval);
    await showThreads();
  } catch (e) { say(e.message, true); }
}

$("new").addEventListener("click", () => { newThread(); $("text").focus(); });

// ---------- messages ----------

function show(node) {
  $("messages").querySelector(".start")?.remove();
  $("messages").append(node);
  $("waiting").hidden = !$("messages").querySelector(".slip");
  node.scrollIntoView({ block: "end" });
  return node;
}

function addMessage(from, text) {
  const node = make("div", { className: `said ${from}` });
  // Lines in [brackets] are written by code: what really changed. Show them as a receipt.
  const receipts = from === "lucy" ? text.match(/^\[.*\]$/gm) ?? [] : [];
  node.append(receipts.length ? text.replace(/^\[.*\]$/gm, "").trim() : text);
  for (const r of receipts) node.append(make("small", { className: "receipt", textContent: r.slice(1, -1) }));
  return show(node);
}

function say(text, wrong = false) {
  $("status").textContent = text;
  $("status").classList.toggle("wrong", wrong);
}

const STEPS = {
  supervisor: "Planning", chat: "Thinking", research: "Looking it up", notes: "Reading your notes",
  tasks: "Checking your tasks", apps: "Checking your calendar", finish: "Finishing",
};

async function* events(reply) {
  const reader = reply.body.pipeThrough(new TextDecoderStream()).getReader();
  let text = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    text += value.replaceAll("\r", "");
    const blocks = text.split("\n\n");
    text = blocks.pop();
    for (const block of blocks) {
      const lines = block.split("\n");
      const part = (name) => lines.filter((l) => l.startsWith(`${name}: `)).map((l) => l.slice(name.length + 2)).join("\n");
      if (part("event")) yield [part("event"), JSON.parse(part("data"))];
    }
  }
}

function busy(on) {
  working = on;
  $("messages").setAttribute("aria-busy", on);
  for (const b of document.querySelectorAll("#send, #new, .slip button, .start button")) b.disabled = on;
}

// One request to Lucy. The key makes it safe to send again: she never does it twice.
// Returns true if she got it.
async function run(path, body) {
  busy(true);
  say("Planning…");
  try {
    const reply = await call("POST", path, {
      json: { ...body, stream: true }, headers: { "Idempotency-Key": crypto.randomUUID?.() ?? `${Date.now()}-${Math.random()}` },
    });
    let ended = false;
    for await (const [kind, data] of events(reply)) {
      if (kind === "step") { say(`${STEPS[data.name.split("/")[0]] ?? "Working"}…`); continue; }
      ended = true;
      if (kind === "error") { say(data.message, true); return false; }
      say("");
      if (kind === "approval") addSlip(data.approval);
      else addMessage("lucy", data.answer);
    }
    if (!ended) { say("The connection was lost. Open this conversation again to see the answer.", true); return true; }
    refresh();
    return true;
  } catch (e) {
    say(e instanceof Problem ? e.message : "The connection was lost. Open this conversation again to see the answer.", true);
    return !(e instanceof Problem);
  } finally {
    busy(false);
  }
}

async function ask(text) {
  if (working || !text.trim()) return;
  if (small.matches) view("chat");
  const mine = addMessage("user", text);
  $("text").value = "";
  fit();
  if (!(await run(`/threads/${thread}/messages`, { text }))) {
    mine.remove(); // not answered: the text goes back, ready to send again
    $("text").value = text;
    fit();
  }
  $("text").focus();
}

$("ask").addEventListener("submit", (event) => { event.preventDefault(); ask($("text").value); });
$("text").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); ask($("text").value); }
});
function fit() {
  $("text").style.height = "auto";
  $("text").style.height = `${$("text").scrollHeight + 2}px`;
}
$("text").addEventListener("input", fit);

// ---------- the approval ----------

function addSlip(approval) {
  const slip = make("section", { className: "slip" });
  slip.setAttribute("aria-label", "Lucy needs your decision");
  const decide = async (decision, feedback) => {
    const body = { id: approval.id, decision, ...(feedback ? { feedback } : {}) };
    const done = await run(`/threads/${thread}/approval`, body);
    if (done) {
      const word = { approve: "Approved", reject: "Not done", revise: `Change: ${feedback}` }[decision];
      const said = make("div", { className: "said user choice", textContent: word });
      slip.replaceWith(said);
      $("waiting").hidden = !$("messages").querySelector(".slip");
    }
  };
  const yes = make("button", { className: "main", textContent: "Approve" });
  yes.addEventListener("click", () => decide("approve"));
  const no = make("button", { textContent: "Don't do it" });
  no.addEventListener("click", () => decide("reject"));
  const change = make("button", { textContent: "Change" });
  const row = make("div", { className: "row" }, yes, change, no);
  change.addEventListener("click", () => {
    const input = make("input", { required: true, maxLength: 1000, placeholder: "For example: make it 4pm" });
    input.setAttribute("aria-label", "What should be different?");
    const form = make("form", { className: "row" }, input, make("button", { className: "main", textContent: "Send change" }));
    form.addEventListener("submit", (event) => { event.preventDefault(); decide("revise", input.value.trim()); });
    row.replaceWith(form);
    input.focus();
  });
  slip.append(
    make("h3", { textContent: "OK to do this?" }),
    make("ul", {}, ...approval.actions.map((a) => make("li", {}, ...readable(a)))),
    row,
  );
  show(slip); // the focus stays in the text box: a stray Enter must not approve anything
}

// "calendar_book_event (date: Thu 2026-12-24, minutes: 30)" becomes "Book event" with one line
// for each value. Nothing is left out: you approve exactly what is on the slip.
function readable(action) {
  const found = action.match(/^[a-z]+_([a-z_]+) \((.*)\)$/s);
  if (!found) return [action];
  const nice = (name) => { const words = name.replaceAll("_", " "); return words[0].toUpperCase() + words.slice(1); };
  const values = found[2].split(/, (?=[a-z_]+: )/).map((part) => {
    const [name, ...rest] = part.split(": ");
    return make("div", {}, make("span", { textContent: nice(name) }), make("span", { textContent: rest.join(": ") }));
  });
  return [make("strong", { textContent: nice(found[1]) }), ...values];
}

// ---------- calendar ----------

const small = matchMedia("(max-width: 820px)"); // a phone
const minutes = (iso) => Number(iso.slice(11, 13)) * 60 + Number(iso.slice(14, 16));
const nice = (date, options) => new Date(`${date}T12:00`).toLocaleDateString("en-GB", options);
const short = (date) => nice(date, { weekday: "short", day: "numeric", month: "short" });
const plus = (date, days) => {
  const d = new Date(`${date}T12:00Z`);
  d.setUTCDate(d.getUTCDate() + days);
  return d.toISOString().slice(0, 10);
};
// The same title always has the same colour, so a weekly meeting is easy to find.
const colour = (name) => {
  let sum = 2166136261; // FNV-1a: it spreads similar words well
  for (const c of name) sum = Math.imul(sum ^ c.codePointAt(0), 16777619) >>> 0;
  return `c${(sum >>> 8) % 5}`;
};
// An event may begin yesterday or end tomorrow: only this day's part is drawn.
const spans = (events, date) => events
  .filter((e) => e.start < plus(date, 1) && e.end > `${date}T00:00`)
  .map((e) => [e, e.start < date ? 0 : minutes(e.start), e.end.slice(0, 10) > date ? 1440 : minutes(e.end)]);
const hours = (all, now) => [
  Math.floor(Math.min(8 * 60, now, ...all.map((s) => s[1])) / 60),
  Math.min(24, Math.max(20, Math.floor(now / 60) + 1, ...all.map((s) => Math.ceil(s[2] / 60)))),
];

function drawDay(ruler, parts, [first, last], { labels = false, now = null } = {}) {
  ruler.replaceChildren();
  for (let h = first; h < last; h++) {
    ruler.append(make("div", { className: "hour", textContent: labels ? `${String(h).padStart(2, "0")}:00` : "" }));
  }
  const at = (m) => `calc(var(--hour) * ${(m - first * 60) / 60})`;
  for (const [e, from, to] of parts) {
    const time = `${e.start.slice(11)} to ${e.end.slice(11)}`;
    const who = e.attendees ? `with ${e.attendees}` : "";
    const box = make("div", { className: `event ${colour(e.title)}`, title: [time, e.title, who].filter(Boolean).join(", ") });
    box.append(make("b", { textContent: e.title }), `${e.start.slice(11)}${who ? ` ${who}` : ""}`);
    box.style.top = at(from);
    box.style.height = `max(1.45rem, calc(var(--hour) * ${(to - from) / 60}))`;
    ruler.append(box);
  }
  if (now !== null) {
    const line = make("div", { className: "now" });
    line.style.top = at(now);
    ruler.append(line);
  }
}

let firstDay = null; // the first day on the Calendar page

async function showWeek() {
  const days = small.matches ? 1 : 7;
  if (!today) return;
  firstDay ??= days === 1 ? today : plus(today, -((new Date(`${today}T12:00Z`).getUTCDay() + 6) % 7));
  const from = firstDay;
  const { now, events } = await get(`/calendar?start=${from}&days=${days}`);
  if (from !== firstDay) return; // you went on while this was loading
  const dates = Array.from({ length: days }, (_, i) => plus(from, i));
  $("week-name").textContent = days === 1
    ? short(from)
    : `${nice(from, { day: "numeric", month: "short" })} to ${nice(dates.at(-1), { day: "numeric", month: "short", year: "numeric" })}`;
  const parts = dates.map((d) => spans(events, d));
  const range = hours(parts.flat(), dates.includes(today) ? minutes(now) : 12 * 60);
  const labels = make("div", { className: "times ruler" });
  drawDay(labels, [], range, { labels: true });
  const heads = dates.map((d) => make("h3", { className: d === today ? "today" : "", textContent: days === 1 ? "" : nice(d, { weekday: "short", day: "numeric" }) }));
  const columns = parts.map((p, i) => {
    const column = make("div", { className: "ruler" });
    drawDay(column, p, range, { now: dates[i] === today ? minutes(now) : null });
    return column;
  });
  $("week").style.setProperty("--days", days);
  $("week").replaceChildren(make("span"), ...heads, labels, ...columns);
}
function move(days) {
  firstDay = days === null || !firstDay ? null : plus(firstDay, days * (small.matches ? 1 : 7));
  showWeek().catch(wrong);
}
$("earlier").addEventListener("click", () => move(-1));
$("this-week").addEventListener("click", () => move(null));
$("later").addEventListener("click", () => move(1));
small.addEventListener("change", () => { if (!$("app").hidden) { move(null); view($("app").dataset.view); } });

// ---------- today and tasks ----------

async function showToday() {
  const day = await get("/today");
  today = day.now.slice(0, 10);
  $("day-name").textContent = nice(today, { weekday: "long", day: "numeric", month: "long" });
  const parts = spans(day.events, today);
  drawDay($("ruler"), parts, hours(parts, minutes(day.now)), { labels: true, now: minutes(day.now) });
  $("strip").replaceChildren(...parts.map(([e]) =>
    make("div", { className: colour(e.title) }, make("b", { textContent: e.start.slice(11) }), e.title)));
  const groups = grouped(day.tasks);
  $("open-tasks").replaceChildren(...(groups.length ? groups
    : [make("p", { className: "none", textContent: "No open tasks. Ask Lucy to add one." })]));
}

const ticked = new Map(); // tasks that you ticked: id -> the timer that will tell the server

function grouped(tasks) {
  const open = tasks.filter((t) => !ticked.has(t.id));
  const group = (name, some, className = "") => some.length
    ? [make("div", { className: `group ${className}` }, make("h3", { textContent: name }), make("ul", { className: "list" }, ...some.map(taskLine)))]
    : [];
  return [
    ...group("Late", open.filter((t) => t.due && t.due < today), "late"),
    ...group("Today", open.filter((t) => t.due === today)),
    ...group("Coming up", open.filter((t) => t.due > today)),
    ...group("No date", open.filter((t) => !t.due)),
  ];
}

function taskLine(task) {
  const tick = make("button", { className: "tick", title: "Done" });
  tick.setAttribute("aria-label", `Done: ${task.title}`);
  tick.addEventListener("click", () => finish(task));
  const line = make("li", {}, tick, make("span", { textContent: task.title }));
  if (task.due && task.due !== today) line.append(make("span", { className: "when", textContent: short(task.due) }));
  return line;
}

async function showTasks() {
  const all = await get("/tasks?done=true");
  const done = all.filter((t) => t.status === "done").sort((a, b) => (a.completed < b.completed ? 1 : -1)).slice(0, 20);
  const parts = grouped(all.filter((t) => t.status === "open"));
  if (!parts.length) parts.push(make("p", { className: "none", textContent: "No open tasks. Ask Lucy to add one." }));
  if (done.length) {
    parts.push(make("div", { className: "group done" }, make("h3", { textContent: "Done" }), make("ul", { className: "list" },
      ...done.map((t) => make("li", {}, make("span", { textContent: t.title }), make("span", { className: "when", textContent: new Date(t.completed).toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short" }) }))))));
  }
  $("all-tasks").replaceChildren(...parts);
}

// A tick can be a mistake. The server hears about it after 5 seconds, or when you leave.
function finish(task) {
  sendTicks(); // only the last one can be undone
  ticked.set(task.id, setTimeout(sendTicks, 5000));
  $("undo").firstElementChild.textContent = `Done: ${task.title}`;
  $("undo").hidden = false;
  redraw();
}
function sendTicks() {
  for (const [id, timer] of ticked) {
    if (timer === null) continue; // on its way
    clearTimeout(timer);
    ticked.set(id, null);
    call("POST", `/tasks/${id}/done`, { keepalive: true })
      .catch((e) => say(`${e.message} The task is still open.`, true))
      .finally(() => { ticked.delete(id); redraw(); });
  }
  $("undo").hidden = true;
}
$("undo").querySelector("button").addEventListener("click", () => {
  for (const [id, timer] of ticked) if (timer !== null) { clearTimeout(timer); ticked.delete(id); }
  $("undo").hidden = true;
  redraw();
});
addEventListener("pagehide", sendTicks);

// ---------- notes ----------

async function showNotes() {
  const files = await get("/notes");
  $("note-list").replaceChildren(...(files.length ? files.map((name) => {
    const remove = make("button", { textContent: "Delete" });
    remove.setAttribute("aria-label", `Delete note: ${name}`);
    remove.addEventListener("click", async () => {
      if (!confirm(`Delete the note “${name}”? This cannot be undone.`)) return;
      try {
        await call("DELETE", `/notes/${encodeURIComponent(name)}`);
        await showNotes();
      } catch (e) { $("note-status").textContent = e.message; }
    });
    return make("li", {}, make("span", { textContent: name }), remove);
  }) : [make("li", { className: "none", textContent: "No notes yet." })]));
}

// ---------- activity ----------

async function showActivity() {
  const lines = await get("/activity");
  const time = { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" };
  $("activity-list").replaceChildren(...(lines.length ? lines.map((a) =>
    make("li", { className: a.result.startsWith("refused") ? "refused" : "" },
      make("span", {}, a.action, make("small", { textContent: a.result })),
      make("span", { className: "when", textContent: new Date(a.at).toLocaleString("en-GB", time) })))
    : [make("li", { className: "none", textContent: "Nothing yet." })]));
}

// ---------- what Lucy sends by herself ----------

// The first paragraph of a briefing is Lucy's own sentence, if it is not a list. The rest is on
// the page already, except for the weather.
function lead(text) {
  const [, ...blocks] = text.split("\n\n");
  const list = (b) => b.includes("\n- ");
  const parts = [];
  if (blocks.length && !list(blocks[0])) parts.push(make("p", { className: "line", textContent: blocks[0] }));
  const weather = blocks.find((b) => b.startsWith("Weather in ") && list(b));
  if (weather) parts.push(make("p", { textContent: weather.replace("\n- ", ": ") }));
  const all = make("details", {}, make("summary", { textContent: "Read the whole briefing" }), make("p", { textContent: blocks.join("\n\n") }));
  return [...parts, all];
}

let drawn = "";
async function showNotices() {
  const sameDay = (n) => new Date(n.created * 1000).toDateString() === new Date().toDateString();
  const all = (await get("/notices")).filter(sameDay);
  const fresh = all.filter((n) => !known.has(n.id));
  const key = all.map((n) => n.id).join();
  if (key !== drawn) { // otherwise an open briefing would close every 30 seconds
    drawn = key;
    const briefing = all.find((n) => n.kind === "briefing");
    const nudges = all.filter((n) => n.kind !== "briefing").slice(0, 3);
    $("lead").replaceChildren(
      ...(briefing ? lead(briefing.text) : []),
      ...nudges.map((n) => make("p", { className: "nudge", textContent: n.text })),
    );
  }
  for (const n of fresh) {
    known.add(n.id);
    if (!firstNotices && !n.seen && "Notification" in window && Notification.permission === "granted") {
      new Notification("Lucy", { body: n.text.slice(0, 200), tag: n.id });
    }
  }
  firstNotices = false;
  if (!document.hidden && fresh.some((n) => !n.seen)) await call("POST", "/notices/seen");
}

$("brief").addEventListener("click", async () => {
  const button = $("brief");
  button.disabled = true;
  button.textContent = "Writing it…";
  try {
    const { job } = await (await call("POST", "/briefing")).json();
    await jobDone(job);
    await showNotices();
  } catch (e) { say(e.message, true); }
  button.textContent = "Brief me";
  button.disabled = false;
});

async function jobDone(id) {
  for (let i = 0; i < 120; i++) {
    const job = await get(`/jobs/${id}`);
    if (job.status === "done") return job;
    if (job.status === "failed" || job.tries > 1) throw new Problem(0, "That did not work. Lucy keeps trying in the background.");
    await new Promise((next) => setTimeout(next, 500));
  }
  throw new Problem(0, "This takes longer than usual. It will appear when it is ready.");
}

const wrong = (e) => { if (e.status !== 401) say(e.message, true); };
const PAGES = { calendar: showWeek, tasks: showTasks, notes: showNotes, activity: showActivity };
async function shown() { // today first: the other pages need its date
  await showToday();
  await Promise.all([showNotices(), PAGES[$("app").dataset.view]?.()]);
}
const redraw = () => shown().catch(wrong);
const refresh = () => Promise.all([showThreads(), shown()]).catch(wrong);
const quiet = () => { if (!$("app").hidden) shown().catch(() => {}); };
setInterval(quiet, 30_000);
document.addEventListener("visibilitychange", () => { if (!document.hidden) quiet(); });

// ---------- settings ----------

const form = $("settings-form");

async function openSettings() {
  try {
    const p = await get("/preferences");
    form.briefing.checked = Boolean(p.briefing_time);
    form.briefing_time.value = p.briefing_time || "07:30";
    form.briefing_time.disabled = !p.briefing_time;
    form.city.value = p.city;
    if (![...form.nudge_minutes.options].some((o) => o.value === String(p.nudge_minutes))) {
      form.nudge_minutes.append(new Option(`${p.nudge_minutes} minutes before`, p.nudge_minutes));
    }
    form.nudge_minutes.value = p.nudge_minutes;
    $("telegram").hidden = !p.telegram.available;
    $("telegram-text").textContent = p.telegram.linked
      ? "Your Telegram is linked. Briefings and reminders go there too."
      : "Talk to Lucy in Telegram. Those messages pass through Telegram's servers.";
    $("telegram-button").textContent = p.telegram.linked ? "Unlink Telegram" : "Link Telegram";
    $("telegram-button").dataset.linked = p.telegram.linked ? "yes" : "";
    $("allow").hidden = !("Notification" in window) || Notification.permission !== "default";
    $("settings-problem").textContent = "";
    if (!$("settings").open) $("settings").showModal();
  } catch (e) { say(e.message, true); }
}
$("open-settings").addEventListener("click", openSettings);
$("close-settings").addEventListener("click", () => $("settings").close());
form.briefing.addEventListener("change", () => { form.briefing_time.disabled = !form.briefing.checked; });
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    await call("PUT", "/preferences", { json: {
      briefing_time: form.briefing.checked ? form.briefing_time.value : "",
      city: form.city.value.trim(), nudge_minutes: Number(form.nudge_minutes.value),
    } });
    $("settings").close();
    say("Settings saved.");
  } catch (e) { $("settings-problem").textContent = e.message; }
});
$("allow").addEventListener("click", async () => { await Notification.requestPermission(); openSettings(); });

$("note").addEventListener("change", async () => {
  const file = $("note").files[0];
  if (!file) return;
  const status = $("note-status");
  status.textContent = `Reading ${file.name}…`;
  try {
    const body = new FormData();
    body.append("content", file);
    const { job } = await (await call("PUT", `/notes/${encodeURIComponent(file.name)}`, { body })).json();
    await showNotes();
    await jobDone(job);
    status.textContent = `Lucy can use ${file.name} now.`;
  } catch (e) { status.textContent = e.message; }
  $("note").value = "";
});

$("telegram-button").addEventListener("click", async () => {
  try {
    if ($("telegram-button").dataset.linked) {
      await call("DELETE", "/telegram");
      return openSettings();
    }
    const { code, minutes: left } = await (await call("POST", "/telegram/code")).json();
    $("telegram-text").textContent = `Send this code to your bot in Telegram: ${code} (it works for ${left} minutes).`;
  } catch (e) { $("settings-problem").textContent = e.message; }
});

// ---------- pages ----------

function view(name) {
  $("app").dataset.view = name;
  for (const b of document.querySelectorAll("button[data-view]")) {
    // On a phone, Tasks and Notes are behind "More".
    const mine = b.dataset.view === name || (b.dataset.view === "more" && ["tasks", "notes", "activity"].includes(name));
    if (mine) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  }
  if (name === "chat") $("messages").scrollTop = $("messages").scrollHeight;
  if (today) PAGES[name]?.().catch(wrong);
}
for (const b of document.querySelectorAll("button[data-view]")) b.addEventListener("click", () => view(b.dataset.view));
$("waiting").addEventListener("click", () => view("chat"));

// ---------- start ----------

async function start() {
  const list = await get("/threads");
  $("login").hidden = true;
  $("app").hidden = false;
  view("today");
  if (list.length) await openThread(list[0].name);
  else newThread();
  await refresh();
}
start().catch((e) => showLogin(e.status === 401 ? "" : e.message));

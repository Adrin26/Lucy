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
    if (t.name === thread) open.setAttribute("aria-current", "true");
    open.addEventListener("click", () => openThread(t.name));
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
  const examples = EXAMPLES.map((text) => {
    const button = make("button", { textContent: text });
    button.addEventListener("click", () => ask(text));
    return make("li", {}, button);
  });
  $("messages").replaceChildren(
    make("div", { className: "start" }, make("h2", { textContent: "What do you need?" }), make("ul", {}, ...examples)),
  );
  for (const b of $("threads").querySelectorAll("[aria-current]")) b.removeAttribute("aria-current");
  view("chat");
}

async function openThread(name) {
  if (working) return;
  try {
    const { messages, approval } = await get(`/threads/${name}`);
    thread = name;
    say("");
    $("messages").replaceChildren();
    for (const m of messages) addMessage(m.from, m.text);
    if (approval) addSlip(approval);
    view("chat");
    await showThreads();
  } catch (e) { say(e.message, true); }
}

$("new").addEventListener("click", () => { newThread(); $("text").focus(); });

// ---------- messages ----------

function show(node) {
  $("messages").querySelector(".start")?.remove();
  $("messages").append(node);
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

// ---------- the order slip ----------

function addSlip(approval) {
  const slip = make("section", { className: "slip" });
  slip.setAttribute("aria-label", "Lucy needs your decision");
  const decide = async (decision, feedback) => {
    const body = { id: approval.id, decision, ...(feedback ? { feedback } : {}) };
    const done = await run(`/threads/${thread}/approval`, body);
    if (done) {
      const word = { approve: "Approved", reject: "Not done", revise: `Change: ${feedback}` }[decision];
      const said = make("div", { className: "said user", textContent: word });
      slip.replaceWith(said);
    }
  };
  const yes = make("button", { className: "main", textContent: "Approve" });
  yes.addEventListener("click", () => decide("approve"));
  const no = make("button", { textContent: "Don't do it" });
  no.addEventListener("click", () => decide("reject"));
  const change = make("button", { textContent: "Change something" });
  const row = make("div", { className: "row" }, yes, no, change);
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

// ---------- today ----------

const minutes = (iso) => Number(iso.slice(11, 13)) * 60 + Number(iso.slice(14, 16));

async function showToday() {
  const day = await get("/today");
  const date = day.now.slice(0, 10);
  $("day-name").textContent = new Date(`${date}T12:00`).toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long" });
  // An event may begin yesterday or end tomorrow: only today's part is drawn.
  const spans = day.events.map((e) => [e, e.start < date ? 0 : minutes(e.start), e.end.slice(0, 10) > date ? 1440 : minutes(e.end)]);
  const now = minutes(day.now);
  const first = Math.floor(Math.min(8 * 60, now, ...spans.map((s) => s[1])) / 60);
  const last = Math.ceil(Math.max(19 * 60, now, ...spans.map((s) => s[2])) / 60);
  const ruler = $("ruler");
  ruler.classList.toggle("empty", !spans.length);
  ruler.replaceChildren();
  for (let h = first; h < last; h++) {
    ruler.append(make("div", { className: "hour" }, make("time", { textContent: `${String(h).padStart(2, "0")}:00` })));
  }
  const at = (m) => `calc(var(--hour) * ${(m - first * 60) / 60})`;
  for (const [e, from, to] of spans) {
    const box = make("div", { className: "event", textContent: `${e.start.slice(11)} ${e.title}`, title: `${e.start.slice(11)} to ${e.end.slice(11)}, ${e.title}` });
    box.style.top = at(from);
    box.style.height = `max(1.4rem, calc(var(--hour) * ${(to - from) / 60}))`;
    ruler.append(box);
  }
  const line = make("div", { className: "now" });
  line.style.top = at(now);
  ruler.append(line);

  const tasks = day.tasks.map((t) => {
    const item = make("li", { textContent: t.title });
    if (t.due) {
      const late = t.due < date;
      const nice = new Date(`${t.due}T12:00`).toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short" });
      const text = late ? `Late, was due ${nice}` : t.due === date ? "Due today" : `Due ${nice}`;
      item.append(make("span", { className: `due${late ? " late" : ""}`, textContent: text }));
    }
    return item;
  });
  $("tasks").replaceChildren(...(tasks.length ? tasks : [make("li", { textContent: "No open tasks. Ask Lucy to add one." })]));
}

// ---------- what Lucy sends by herself ----------

async function showNotices() {
  const all = (await get("/notices")).slice(0, 5);
  const fresh = all.filter((n) => !known.has(n.id));
  if (!fresh.length) return;
  $("notices").replaceChildren(...all.map((n, i) => {
    const [head, ...rest] = n.text.split("\n");
    if (!rest.length) return make("div", { className: `notice${n.seen ? "" : " new"}`, textContent: head });
    const box = make("details", { className: `notice${n.seen ? "" : " new"}`, open: i === 0 && !n.seen });
    box.append(make("summary", { textContent: `Briefing, ${head}` }), make("p", { textContent: rest.join("\n").trim() }));
    return box;
  }));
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

function refresh() {
  return Promise.all([showThreads(), showToday(), showNotices()]).catch((e) => { if (e.status !== 401) say(e.message, true); });
}
const quiet = () => { if (!$("app").hidden) Promise.all([showToday(), showNotices()]).catch(() => {}); };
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
    $("settings-problem").textContent = $("note-status").textContent = "";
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

// ---------- small screens show one part at a time ----------

function view(name) {
  $("app").dataset.view = name;
  for (const b of document.querySelectorAll("[data-show]")) b.setAttribute("aria-pressed", b.dataset.show === name);
}
for (const b of document.querySelectorAll("[data-show]")) b.addEventListener("click", () => view(b.dataset.show));

// ---------- start ----------

async function start() {
  const list = await get("/threads");
  $("login").hidden = true;
  $("app").hidden = false;
  if (list.length) await openThread(list[0].name);
  else newThread();
  await refresh();
}
start().catch((e) => showLogin(e.status === 401 ? "" : e.message));

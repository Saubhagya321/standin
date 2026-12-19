"use strict";
const $ = (id) => document.getElementById(id);
// The token arrives after the # so it never reaches a server log, then leaves the address bar.
const fromUrl = new URLSearchParams(location.hash.slice(1)).get("token");
if (fromUrl) { sessionStorage.setItem("token", fromUrl); history.replaceState(null, "", "/"); }
const token = sessionStorage.getItem("token") || "";
let agentName = "Asha", mid = null, call = null, watching = null, expect = 0, wasLive = false, momAt, dirty = false;

function notice(msg) { $("notice").textContent = msg || ""; $("notice").hidden = !msg; }

async function api(path, method = "GET", body) {
  const form = body instanceof FormData;
  const r = await fetch(path, {
    method, headers: { "X-Standin-Token": token, ...(body && !form ? { "Content-Type": "application/json" } : {}) },
    body: form ? body : body && JSON.stringify(body),
  });
  if (!r.ok) {
    const d = await r.json().catch(() => ({}));
    throw new Error(r.status === 401 ? "This page has no valid access token. Open the link printed in the terminal." :
      typeof d.detail === "string" ? d.detail : `Request failed (${r.status})`);
  }
  return r;
}
const act = (btn, busy, fn) => btn.addEventListener("click", async () => {
  const label = btn.textContent; btn.disabled = true; btn.textContent = busy; notice();
  try { await fn(); } catch (e) { notice(e.message); } finally { btn.disabled = false; btn.textContent = label; }
});

// ---------- meetings
async function refresh(select) {
  const list = await (await api("/api/meetings")).json();
  $("meetings").replaceChildren(...list.map((m) => new Option(m.title, m.id)));
  if (select) $("meetings").value = select;
  if (list.length) await show($("meetings").value);
  else notice("Create a meeting to begin.");
}
async function show(id) {
  call?.end();
  mid = id; wasLive = false; notice();
  const m = await (await api(`/api/meetings/${id}`)).json();
  document.querySelector("main").hidden = false;
  $("docs").replaceChildren(...m.docs.map((d) => li(`${d.name} (${d.chars.toLocaleString()} characters)`)));
  $("brief").value = m.brief;
  showTurns(m.turns); showMom(m.mom, m.mom_state); watch();
}
const li = (t) => Object.assign(document.createElement("li"), { textContent: t });
$("meetings").onchange = (e) => show(e.target.value).catch((x) => notice(x.message));
$("new").onsubmit = async (e) => {
  e.preventDefault();
  try { const r = await (await api("/api/meetings", "POST", { title: $("title").value })).json(); $("title").value = ""; await refresh(r.id); }
  catch (x) { notice(x.message); }
};

// ---------- where she is now
let looking = null;
async function where() {
  clearTimeout(looking);
  try {
    const { places } = await (await api("/api/where")).json();
    $("where").hidden = !places.length;
    $("where").querySelector("p").replaceChildren(`${agentName} is in: `, ...places.flatMap((x, i) => {
      const name = x.title ? `“${x.title}” ` : x.link ? "" : "a meeting ";
      const link = x.link ? Object.assign(document.createElement("a"), { href: x.link, target: "_blank", rel: "noopener noreferrer", textContent: x.link.replace("https://", "") }) : "";
      return [i ? "; " : "", name, link, x.link ? ` (${x.how})` : `(${x.how})`];
    }));
  } catch { $("where").hidden = true; }
  looking = setTimeout(where, document.hidden ? 20000 : 5000);
}
document.addEventListener("visibilitychange", () => document.hidden || where());
act($("out"), "Taking her out…", async () => {
  try { await api("/api/leave", "POST"); await new Promise((r) => setTimeout(r, 3000)); } finally { await where(); if (mid) watch(); }
});

// ---------- prepare
async function upload(files) {
  const bad = []; let hidden = 0;
  for (const f of files) {
    const fd = new FormData(); fd.append("file", f);
    try { const r = await (await api(`/api/meetings/${mid}/docs`, "POST", fd)).json(); hidden += r.private; if (r.suspicious) bad.push(`${f.name} contains text giving orders to an AI assistant. That part was removed; check who sent it`); } catch (e) { bad.push(`${f.name}: ${e.message}`); }
  }
  const m = await (await api(`/api/meetings/${mid}`)).json();
  $("docs").replaceChildren(...m.docs.map((d) => li(`${d.name} (${d.chars.toLocaleString()} characters)`)));
  if (hidden) bad.push(`${hidden} private passage${hidden > 1 ? "s" : ""} will be kept from your stand-in`);
  notice(bad.join(". "));
}
$("files").onchange = (e) => { upload([...e.target.files]).catch((x) => notice(x.message)); e.target.value = ""; };
for (const t of ["dragover", "dragleave", "drop"]) $("drop").addEventListener(t, (e) => {
  e.preventDefault(); $("drop").classList.toggle("over", t === "dragover");
  if (t === "drop") upload([...e.dataTransfer.files]).catch((x) => notice(x.message));
});
act($("mkbrief"), "Writing brief…", async () => { $("brief").value = (await (await api(`/api/meetings/${mid}/brief`, "POST")).json()).brief; });
act($("savebrief"), "Saving…", () => api(`/api/meetings/${mid}/brief`, "PUT", { brief: $("brief").value }));

// ---------- the real meeting
function showTurns(list) { if (list.length === $("turns").children.length) return; $("turns").replaceChildren(); list.forEach((t) => addTurn(t.speaker, t.text)); }
function showBot(b) {
  const away = b.state === "joining" || b.state === "live";
  $("send").hidden = !b.bot; $("botstate").textContent = b.text;
  $("recall").hidden = !away || b.tab; $("go").hidden = away && !b.tab; $("link").disabled = $("go").disabled = $("named").disabled = $("call").disabled = $("stage").disabled = away;
  return away;
}
async function watch() {
  clearTimeout(watching); const id = mid;
  try {
    const b = await (await api(`/api/meetings/${id}/bot`)).json(); if (id !== mid) return;
    const away = showBot(b);
    if (wasLive && b.state === "over") expect = Math.max(expect, Date.now() + 300000);  // if she finished alone, the minutes are still being drafted
    wasLive = b.state === "live";
    if (b.state === "live" || (b.state === "over" && !call)) {
      const m = await (await api(`/api/meetings/${id}`)).json();
      if (id === mid && !call) { showTurns(m.turns); if (m.mom && m.mom.at !== momAt && !dirty) showMom(m.mom, m.mom_state); }
    }
    if (away || Date.now() < expect) watching = setTimeout(watch, 3000);
  } catch (e) { if (id === mid) { $("botstate").textContent = e.message; watching = setTimeout(watch, 10000); } }
}
// The meeting tab is a page of its own, because everyone in the meeting sees it and this page holds your notes.
$("stage").onclick = async () => {
  notice(); const tab = window.open("", "_blank");
  try {
    await api(`/api/meetings/${mid}/brief`, "PUT", { brief: $("brief").value });
    if (!tab) throw new Error("The browser blocked the new tab. Allow pop-ups for this page and try again.");
    tab.location = `/stage#meeting=${mid}&mode=${$("named").checked ? "meeting" : "direct"}`;
    expect = Date.now() + 900000; watch();
  } catch (x) { tab?.close(); notice(x.message); }
};
$("send").onsubmit = async (e) => {
  e.preventDefault(); notice(); $("go").disabled = true;
  try {
    await api(`/api/meetings/${mid}/brief`, "PUT", { brief: $("brief").value });
    showBot(await (await api(`/api/meetings/${mid}/bot`, "POST", { link: $("link").value, group: $("named").checked })).json());
    watching = setTimeout(watch, 3000);
  } catch (x) { notice(x.message); } finally { $("go").disabled = false; }
};
act($("recall"), "Asking…", async () => { await api(`/api/meetings/${mid}/bot`, "DELETE"); watch(); });

// ---------- live call
function addTurn(who, text) {
  const agent = who === agentName, el = document.createElement("li"), b = document.createElement("b");
  if (agent) el.className = "agent";
  b.textContent = who;
  const cut = text.endsWith(" [interrupted]");
  el.append(b, cut ? text.slice(0, -14) : text);
  if (cut) el.append(Object.assign(document.createElement("div"), { className: "cut", textContent: "Interrupted here" }));
  $("turns").append(el); $("turns").scrollTop = 1e9;
}
const state = (t) => { $("state").textContent = t; };

async function startCall() {
  await api(`/api/meetings/${mid}/brief`, "PUT", { brief: $("brief").value });
  call = new Call({ token, meeting: mid, mode: $("group").checked ? "meeting" : "direct", onevent: onEvent,
    onlost: () => state("Connection lost, reconnecting"),
    onend: (why) => {
      call = null; if (why) notice(why);
      $("call").textContent = "Start talking"; state("Rehearsal ended. Draft the minutes when you are ready.");
      for (const el of $("type").elements) el.disabled = true;
    } });
  $("call").textContent = "End rehearsal";
  for (const el of $("type").elements) el.disabled = false;
  draw();
  const c = call;
  try { await c.listen(await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } })); }
  catch { if (!c.over) notice("No microphone available, so type instead. To talk, allow the microphone for this page and start again."); }
}
function onEvent(d) {
  if (d.type === "ready") state("Listening");
  else if (d.type === "listening") state("Hearing you");
  else if (d.type === "turn") { addTurn(d.speaker, d.text); state(d.speaker === agentName ? "Listening" : "Thinking"); }
  else if (d.type === "speaking") state(`${agentName} is speaking`);
  else if (d.type === "silent") state(`Noted. Say “${agentName}” to get an answer`);
  else if (d.type === "ignored") state("Listening");
  else if (d.type === "error") notice(d.message);
  else if (d.type === "timing") {
    const t = d.data, s = (v) => (v / 1000).toFixed(1) + " s";
    $("timing").textContent = `Last reply began ${s(t.reply_ms)} after you stopped: ` +
      (t.endpoint_ms ? `waited ${s(t.endpoint_ms)} to be sure you were done, ` : "") +
      (t.guard ? "answered by a fixed rule. " : `thinking ${s(t.llm_first_clause_ms)}, voice ${s(t.tts_first_ms)}. `) + `${d.tokens.toLocaleString()} tokens used so far.`;
  }
}
$("call").onclick = () => { notice(); call ? call.end() : startCall().catch((e) => notice(e.message)); };
$("type").onsubmit = (e) => {
  e.preventDefault(); const t = $("line").value.trim();
  if (t && call?.ready) { call.say(t); $("line").value = ""; }
};

const draw = lanes($("lanes"), () => call, () => ["Guest", agentName]);

// ---------- minutes
const lines = (id) => $(id).value.split("\n").map((x) => x.trim()).filter(Boolean);
$("mom").addEventListener("input", () => { dirty = true; });
function showMom(m, st) {
  $("mom").hidden = !m; dirty = false; momAt = m?.at; if (!m) return;
  $("m-sum").value = m.summary; $("m-dec").value = m.decisions.join("\n"); $("m-open").value = m.open_questions.join("\n");
  $("m-act").value = m.action_items.map((a) => [a.task, a.owner, a.due].join(" | ")).join("\n");
  $("flags").hidden = !m.flags?.length; $("flags").querySelector("ul").replaceChildren(...(m.flags || []).map(li));
  $("eml").hidden = st !== "approved";
  $("momstate").textContent = st === "approved" ? "Approved. Nothing has been sent; the download opens as a draft in your mail app." : "Draft. Nothing leaves this computer until you approve it.";
}
const readMom = () => ({ summary: $("m-sum").value, decisions: lines("m-dec"), open_questions: lines("m-open"),
  action_items: lines("m-act").map((l) => { const [task, owner = "", due = ""] = l.split("|").map((x) => x.trim()); return { task, owner, due }; }) });
const saveMom = async () => showMom(await (await api(`/api/meetings/${mid}/mom`, "PUT", readMom())).json(), "draft");
act($("mkmom"), "Drafting minutes…", async () => showMom(await (await api(`/api/meetings/${mid}/mom`, "POST")).json(), "draft"));
act($("savemom"), "Saving…", saveMom);
act($("approve"), "Approving…", async () => { const m = readMom(); await saveMom(); await api(`/api/meetings/${mid}/mom/approve`, "POST"); showMom({ ...m, flags: [] }, "approved"); });
act($("eml"), "Preparing…", async () => {
  const url = URL.createObjectURL(await (await api(`/api/meetings/${mid}/mom.eml`)).blob());
  Object.assign(document.createElement("a"), { href: url, download: "minutes.eml" }).click(); setTimeout(() => URL.revokeObjectURL(url), 5000);
});

(async () => {
  const h = await (await fetch("/healthz")).json(); agentName = h.agent;
  $("engine").textContent = `Speech: ${h.asr}. Voice: ${h.tts}. Language model: ${h.llm}.${h.guardrails ? "" : " Answer checks are off."}`;
  draw(); where(); await refresh();
})().catch((e) => notice(e.message));

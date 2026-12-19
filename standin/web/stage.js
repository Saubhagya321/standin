"use strict";
// The tab that is shown in a real meeting. It hears the meeting's tab and speaks through this one.
const $ = (id) => document.getElementById(id);
const token = sessionStorage.getItem("token") || "", about = new URLSearchParams(location.hash.slice(1));
let call = null, agent = "Asha", owner = "", lock = null;
const notice = (t) => { $("notice").textContent = t || ""; $("notice").hidden = !t; };
const state = (t) => { $("state").textContent = t; };
const idle = () => (about.get("mode") === "direct" ? "Listening" : `Listening. Say “${agent}” to ask a question`);
function role() {
  $("role").textContent = `AI assistant for ${owner}${call?.away ? ", who has stepped away" : ""}. Taking written notes for ${owner} to review. No sound is kept.`;
  $("alone").textContent = call?.away ? "I’m back" : "Carry on without me"; $("alone").setAttribute("aria-pressed", String(!!call?.away));
}
// A sleeping computer ends the call. The browser gives this up by itself when the tab is hidden, so it is asked for again.
async function stayAwake(on) {
  if (!on) { const was = lock; lock = null; was?.release().catch(() => {}); return true; }
  try { lock = await navigator.wakeLock.request("screen"); return true; } catch { return false; }
}
document.addEventListener("visibilitychange", () => { if (call?.away && !document.hidden) stayAwake(true); });
const draw = lanes($("lanes"), () => call, () => ["Meeting", agent], 2);

async function meetingSound() {
  if (!navigator.mediaDevices?.getDisplayMedia) throw new Error("This browser cannot share a tab’s sound. Use Chrome or Edge on a computer.");
  let s;
  try {
    s = await navigator.mediaDevices.getDisplayMedia({ video: true, selfBrowserSurface: "exclude", systemAudio: "exclude", monitorTypeSurfaces: "exclude",
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, suppressLocalAudioPlayback: false } });
  } catch { throw new Error("No tab was chosen. Choose Start listening again and pick the meeting’s tab."); }
  s.getVideoTracks().forEach((t) => t.stop());  // only the sound is wanted; the picture is never looked at
  if (!s.getAudioTracks().length) throw new Error("That tab came without sound. Try again, pick the meeting’s tab and leave “Also share tab audio” on.");
  return new MediaStream(s.getAudioTracks());
}

$("start").onclick = async () => {
  notice(); $("start").disabled = true;
  try {
    const sound = await meetingSound();
    const c = call = new Call({ token, meeting: about.get("meeting"), mode: about.get("mode") === "direct" ? "direct" : "meeting", real: true,
      onevent(d) {
        if (d.type === "ready") state(idle());
        else if (d.type === "listening") state("Hearing someone");
        else if (d.type === "turn" && d.speaker !== agent) { $("caption").textContent = ""; state("Thinking"); }
        else if (d.type === "turn" || d.type === "speaking") { $("caption").textContent = d.text.replace(" [interrupted]", "…"); state(d.type === "speaking" ? "Speaking" : idle()); }
        else if (["silent", "ignored", "timing", "clear"].includes(d.type)) state(idle());
      },
      onlost() { state("Reconnecting"); },
      onend(why) {
        call = null; stayAwake(false); role(); $("setup").hidden = false; $("controls").hidden = true; $("caption").textContent = ""; $("start").disabled = false;
        state(`${agent} has left the meeting.`); notice(why);
      } });
    sound.getAudioTracks()[0].onended = () => c.end(c.away ? "The meeting’s tab was closed or stopped sharing its sound, so she left. The draft minutes are on the main page in a moment." :
      "The meeting’s tab stopped sharing its sound. Choose Start listening to carry on.");
    $("setup").hidden = true; $("controls").hidden = false; draw();
    await c.listen(sound);
  } catch (e) { if (call) call.end(e.message); else notice(e.message); $("start").disabled = false; }
};
$("leave").onclick = () => call?.end();
$("alone").onclick = async () => {
  if (!call) return;
  call.alone(!call.away); role(); notice();
  if (!await stayAwake(call.away) && call?.away) notice("This computer may go to sleep and end the call. Turn off sleep in its settings before you go.");
};

(async () => {
  const r = await fetch("/api/status", { headers: { "X-Standin-Token": token } });
  if (!r.ok || !about.get("meeting")) { $("start").disabled = true; return notice("Open this page from your meeting in Standin, with the button there."); }
  const d = await r.json(); agent = d.agent; owner = d.owner;
  document.title = `${agent}, AI assistant`; $("name").textContent = agent;
  role();
  draw();
})().catch(() => notice("Standin is not answering. Check that it is running."));

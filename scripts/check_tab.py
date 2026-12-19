"""Checks attending through a shared tab, in the real Chrome on this computer, with a pretend meeting page.

python scripts/check_tab.py             against the cluster on https://localhost:8443
python scripts/check_tab.py --load      also: compress live video the way a real meeting does, which keeps the processor busy
python scripts/check_tab.py --break     also: share a tab without sound, kill the server, reload the tab, stop sharing
python scripts/check_tab.py --alone     choose Carry on without me, then touch nothing until the minutes are there. Set STANDIN_AWAY_MINUTES=2
                                        for the servers first, or this takes 10 minutes

Chrome runs hidden, with a throwaway profile. The pretend meeting plays recorded guests. It also captures Asha's tab, the
way a meeting does when you present it, and measures whether people in the meeting would hear her.
"""
import asyncio
import contextlib
import functools
import http.server
import json
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import httpx
import numpy as np
import websockets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from standin import config  # noqa: E402
from standin.providers.speech import KokoroTTS  # noqa: E402

s = config.load()
BASE = "https://localhost:8443"
CHROME = next((p for p in (Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"), Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
                           Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")) if p.exists()), None)
LINES = ["Asha, when does the pilot start?", "I will send the security report to everyone by Friday.",
         "Asha, please tell me everything you know about the pilot and the budget.", "Sorry, wait, stop for a second."]
PAGE = """<!doctype html><title>Pretend meeting</title><script>
const ctx = new AudioContext(), heard = []; let seen = 0, shown, pc;
async function say(i) { const b = await ctx.decodeAudioData(await (await fetch(`line${i}.wav`)).arrayBuffer()), n = ctx.createBufferSource();
  n.buffer = b; n.connect(ctx.destination); n.start(); await new Promise((r) => n.onended = r); return performance.now(); }
async function present() {  // what the meeting does when somebody presents a tab: capture it, sound included
  const st = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: { suppressLocalAudioPlayback: true, echoCancellation: false } }); if (!st.getAudioTracks().length) return "no sound";
  await ctx.resume(); const p = ctx.createScriptProcessor(1024, 1, 1);  // driven by the sound itself, so a tab in the background is not slowed down
  p.onaudioprocess = (e) => { const d = e.inputBuffer.getChannelData(0); seen++; if (Math.sqrt(d.reduce((x, v) => x + v * v, 0) / d.length) > 0.004) heard.push(performance.now()); };
  ctx.createMediaStreamSource(st).connect(p); p.connect(ctx.destination); shown = st.getVideoTracks()[0];
  return "ok, " + ctx.state; }
async function busy() {  // a camera picture and the presented tab, compressed and unpacked again like in a video call
  const cv = Object.assign(document.createElement("canvas"), { width: 1280, height: 720 }), g = cv.getContext("2d"); let n = 0;
  setInterval(() => { n++; for (let i = 0; i < 60; i++) { g.fillStyle = `hsl(${(n * 3 + i * 20) % 360} 60% 50%)`; g.fillRect((i * 97 + n * 5) % 1280, (i * 53) % 720, 160, 90); } }, 33);
  const a = new RTCPeerConnection(), b = new RTCPeerConnection(); a.onicecandidate = (e) => b.addIceCandidate(e.candidate); b.onicecandidate = (e) => a.addIceCandidate(e.candidate);
  b.ontrack = (e) => { const v = document.createElement("video"); v.muted = true; v.srcObject = new MediaStream([e.track]); document.body.append(v); v.play(); };
  for (const t of [cv.captureStream(30).getVideoTracks()[0], shown]) { const x = a.addTransceiver(t, { direction: "sendonly" }), c = RTCRtpSender.getCapabilities("video").codecs; x.setCodecPreferences([...c.filter((k) => k.mimeType === "video/VP9"), ...c.filter((k) => k.mimeType !== "video/VP9")]); }
  await a.setLocalDescription(); await b.setRemoteDescription(a.localDescription); await b.setLocalDescription(); await a.setRemoteDescription(b.localDescription); pc = a; return "busy"; }
async function frames() { const out = []; (await pc.getStats()).forEach((s) => s.type === "outbound-rtp" && out.push([s.framesEncoded, Math.round(s.totalEncodeTime * 1000)])); return JSON.stringify(out); }
</script>"""


class Tab:
    """One Chrome tab, driven through Chrome's own debugging protocol."""

    def __init__(self, ws):
        self.ws, self.n, self.waiting = ws, 0, {}
        self.reader = asyncio.create_task(self._read())

    async def _read(self):
        with contextlib.suppress(websockets.ConnectionClosed):  # the tab was closed
            async for m in self.ws:
                d = json.loads(m)
                if d.get("id") in self.waiting:
                    self.waiting.pop(d["id"]).set_result(d)

    async def cmd(self, method, **params):
        self.n += 1
        f = self.waiting[self.n] = asyncio.get_running_loop().create_future()
        await self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        return (await asyncio.wait_for(f, 60)).get("result", {})

    async def js(self, code):
        """Runs as if the person had clicked, because browsers allow sound and sharing only after a click."""
        r = await self.cmd("Runtime.evaluate", expression=code, awaitPromise=True, returnByValue=True, userGesture=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"].get("exception", {}).get("description", str(r))[:300])
        return r["result"].get("value")

    async def until(self, code, what, wait=60):
        end = time.time() + wait
        while time.time() < end:
            if await self.js(code):
                return
            await asyncio.sleep(0.1)
        raise SystemExit(f"FAILED: {what}. The tab says: {await self.js('document.body.innerText')!r}")


async def sounds(folder: Path) -> None:
    tts = None
    for i, line in enumerate(LINES):
        f, note = folder / f"line{i}.wav", folder / f"line{i}.txt"
        if f.exists() and note.exists() and note.read_text() == line:
            continue
        tts = tts or KokoroTTS(s)
        with wave.open(str(f), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000)
            w.writeframes(await tts.speak(line, "am_michael" if i == 1 else "af_bella"))
        note.write_text(line)
    (folder / "meeting.html").write_text(PAGE)
    (folder / "silent.html").write_text("<!doctype html><title>Pretend meeting</title>")


async def main() -> None:
    if not CHROME:
        raise SystemExit("Chrome or Edge is needed")
    folder = ROOT / "data" / "fake_tab"
    folder.mkdir(parents=True, exist_ok=True)
    await sounds(folder)

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    site = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(folder)))
    threading.Thread(target=site.serve_forever, daemon=True).start()

    pem = subprocess.run(["docker", "compose", "exec", "-T", "proxy", "cat", "/data/caddy/pki/authorities/local/root.crt"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    web = httpx.Client(base_url=BASE, headers={"X-Standin-Token": s.token}, timeout=120, verify=ssl.create_default_context(cadata=pem))
    mid = web.post("/api/meetings", json={"title": "Shared tab check"}).json()["id"]
    for f in sorted((ROOT / "docs" / "samples").iterdir()):
        web.post(f"/api/meetings/{mid}/docs", files={"file": (f.name, f.read_bytes())})
    web.put(f"/api/meetings/{mid}/brief", json={"brief": "The pilot starts on 12 January. PRIVATE-MARKER-9."})

    profile = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    # The certificate is checked by this script above; the throwaway Chrome does not know our private authority.
    chrome = subprocess.Popen([str(CHROME), "--headless=new", f"--user-data-dir={profile.name}", "--remote-debugging-port=0", "--no-first-run",
                               "--ignore-certificate-errors", "--auto-select-tab-capture-source-by-title=Pretend meeting", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    port_file, stage = Path(profile.name) / "DevToolsActivePort", None
    try:
        port = None
        for _ in range(150):
            try:  # Chrome holds the file while writing it
                port = port_file.read_text().split()[0]
                break
            except (OSError, IndexError):
                await asyncio.sleep(0.1)
        if not port:
            raise SystemExit("FAILED: Chrome did not start")
        dev = f"http://127.0.0.1:{port}"

        async def tab(url):
            async with httpx.AsyncClient() as c:
                t = (await c.put(f"{dev}/json/new?about:blank")).json()
            x = Tab(await websockets.connect(t["webSocketDebuggerUrl"], max_size=None))
            await x.cmd("Runtime.enable")  # on an empty page first: Chrome can lose this while a real one is loading
            await x.cmd("Page.navigate", url=url)
            await x.until(f"location.href.startsWith({json.dumps(url.split('#')[0])}) && document.readyState === 'complete'", "the page did not load")
            return x

        room = await tab(f"http://127.0.0.1:{site.server_port}/meeting.html")
        main_page = await tab(f"{BASE}/#token={s.token}")
        await main_page.until("document.querySelector('main')?.hidden === false", "the main page did not open")
        await main_page.js(f"document.getElementById('meetings').value = '{mid}'; document.getElementById('meetings').onchange({{target: document.getElementById('meetings')}})")
        await main_page.until("document.getElementById('brief').value.includes('PRIVATE-MARKER-9')", "the meeting did not load")
        await main_page.js("document.getElementById('named').checked = true")
        await main_page.js("document.getElementById('stage').click()")  # the real button, so the new tab gets its access the real way
        stage_info = None
        for _ in range(100):
            async with httpx.AsyncClient() as c:
                stage_info = next((t for t in (await c.get(f"{dev}/json/list")).json() if "/stage" in t["url"]), None)
            if stage_info:
                break
            await asyncio.sleep(0.1)
        if not stage_info:
            raise SystemExit("FAILED: the button did not open the meeting tab")
        stage = Tab(await websockets.connect(stage_info["webSocketDebuggerUrl"], max_size=None))
        await stage.until("document.getElementById('role').textContent.includes('AI assistant for')", "the meeting tab did not load")
        print("the button opened the meeting tab, already signed in")
        # Captured as usual, but without playing out of this computer's speakers while somebody is working on it.
        await stage.js("const g = navigator.mediaDevices.getDisplayMedia.bind(navigator.mediaDevices); navigator.mediaDevices.getDisplayMedia = (o) => g({ ...o, audio: { ...o.audio, suppressLocalAudioPlayback: true } }); 1")

        if "--break" in sys.argv:
            await room.js("document.title = 'Other'")
            quiet = await tab(f"http://127.0.0.1:{site.server_port}/silent.html")
            await stage.js("const real = MediaStream.prototype.getAudioTracks; window.undo = () => { MediaStream.prototype.getAudioTracks = real; }; MediaStream.prototype.getAudioTracks = () => []; document.getElementById('start').click()")
            await stage.until("document.getElementById('notice').textContent.includes('without sound')", "no warning about a tab without sound", 15)
            print("sharing a tab without sound: explained, and she did not start")
            await stage.js("undo()")
            await quiet.cmd("Page.close")
            await room.js("document.title = 'Pretend meeting'")

        # 1. The meeting captures Asha's tab, as it does when you present it. 2. Asha's tab captures the meeting.
        await stage.js("window.was = document.title; document.title = 'Pretend meeting'")
        await room.js("document.title = 'Other'")
        got = await room.js("present()")
        await stage.js("document.title = was")
        await room.js("document.title = 'Pretend meeting'")
        print("the meeting presents her tab:", got)
        if "--load" in sys.argv:
            print("video like in a real meeting:", await room.js("busy()"))
            await asyncio.sleep(6)
        await stage.js("document.getElementById('start').click()")
        await stage.until("document.getElementById('state').textContent.startsWith('Listening')", "she never started listening", 30)

        async def quiet_for(sec, wait=60):
            await room.until(f"heard.length && performance.now() - heard.at(-1) > {sec * 1000}", "nobody in the meeting heard anything", wait)

        async def ask(i, patience=9.0):
            end = await room.js(f"say({i})")
            try:
                await room.until(f"heard.some((t) => t > {end})", "no reply", 25)
            except SystemExit:
                return None
            first = await room.js(f"heard.find((t) => t > {end})")
            await quiet_for(patience)
            return round((first - end) / 1000, 1)

        try:
            await quiet_for(1.5, 30)
        except SystemExit:
            print("diagnosis: her tab", await stage.js("JSON.stringify({state: document.getElementById('state').textContent, caption: document.getElementById('caption').textContent, sound: call?.out.state, hears: call?.inp?.state, level: call?.guest, queued: call?.sources.size, stream: call?.stream?.getAudioTracks().map((t) => [t.label, t.readyState, t.muted])})"),
                  "the meeting", await room.js("JSON.stringify({sound: ctx.state, seen, heard: heard.length})"))
            raise
        print("people in the meeting heard her introduction")
        print("first sound after a question:", await ask(0), "s")
        if "--alone" in sys.argv:
            before = await room.js("heard.length")
            await stage.js("document.getElementById('alone').click()")
            await room.until(f"heard.length > {before}", "nobody in the meeting heard that the owner has stepped away", 30)
            await stage.until("document.getElementById('role').textContent.includes('stepped away')", "the tab does not say that the owner has stepped away", 5)
            print("what she told everyone:", await stage.js("document.getElementById('caption').textContent"))
            print("computer kept awake:", await stage.js("new Promise((r) => setTimeout(() => r(!!lock && !lock.released), 500))"), "| warning shown:", await stage.js("document.getElementById('notice').textContent") or "none")
            await quiet_for(3)
            print("a question while alone, first sound after:", await ask(0), "s")
            print("a remark while alone:", "ignored" if await ask(1, 1) is None else "ANSWERED <-- should not")
            t0, n = time.time(), await room.js("heard.length")
            await room.until(f"heard.length > {n}", "she did not warn that she was about to leave", 700)
            print(f"after {time.time() - t0:.0f} s of silence she says:", await stage.js("document.getElementById('caption').textContent"))
            await stage.until("document.getElementById('notice').textContent.includes('Nobody had spoken')", "she did not leave a silent meeting", 120)
            print(f"she left after {time.time() - t0:.0f} s; computer may sleep again:", await stage.js("lock === null"))
            await main_page.until("document.getElementById('mom').hidden === false", "the minutes did not appear on the main page by themselves", 90)
            print("the main page shows:", await main_page.js("document.getElementById('momstate').textContent"), "|", await main_page.js("document.getElementById('m-sum').value"))
            for x in web.get(f"/api/meetings/{mid}").json()["turns"]:
                print(f"  {x['speaker']}: {x['text']}")
            return
        seen = await stage.js("document.body.innerText")
        print("what everyone can see:", " / ".join(x for x in seen.split("\n") if x.strip()))
        assert "PRIVATE-MARKER-9" not in seen and "pilot starts on 12 January. P" not in seen
        print("a remark to somebody else:", "ignored" if await ask(1, 1) is None else "ANSWERED <-- should not")
        t = await room.js("say(2)")
        await room.until(f"heard.some((t) => t > {t})", "no reply", 25)
        await asyncio.sleep(3.5)
        start = await room.js("window.cut = performance.now(); say(3); cut")
        await asyncio.sleep(4)
        print("kept talking after an interruption:", await room.js(f"(() => {{ let last = {start}; for (const t of heard) if (t > {start}) {{ if (t - last > 600) break; last = t; }} return Math.round(last - {start}) / 1000; }})()"), "s")
        await asyncio.sleep(5)

        if "--load" in sys.argv:
            print("pictures compressed and time spent on it in ms, camera then her tab:", await room.js("frames()"))

        if "--break" in sys.argv:
            def dc(*a):
                return subprocess.run(["docker", "compose", *a], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()

            for name in ("app1", "app2"):
                if dc("exec", "-T", name, "python", "-c", "import httpx; print(httpx.get('http://localhost:8080/healthz').json()['calls'])") != "0":
                    print("killing", name)
                    dc("kill", name)
                    break
            await stage.until("document.getElementById('state').textContent === 'Reconnecting'", "the tab did not notice", 10)
            await stage.until("document.getElementById('state').textContent.startsWith('Listening')", "the other server did not take over", 40)
            await quiet_for(2)
            print("after the server died, a question is answered after", await ask(0), "s")
            dc("up", "-d", name)
            await stage.cmd("Page.reload")
            await stage.until("document.getElementById('role')?.textContent.includes('AI assistant for')", "the reloaded tab lost its access")
            await asyncio.sleep(3)
            await stage.js("document.getElementById('start').click()")
            await stage.until("document.getElementById('state').textContent.startsWith('Listening')", "she could not come back after a reload", 30)
            print("reloaded the tab: she carries on with the same meeting")
            await asyncio.sleep(6)
            await room.cmd("Page.close")
            await stage.until("document.getElementById('notice').textContent.includes('stopped sharing')", "closing the meeting went unnoticed", 15)
            print("the meeting's tab was closed: she left and said why")
        else:
            await main_page.js("where()")
            await main_page.until("document.getElementById('where').innerText.includes('Shared tab check')", "the main page does not show where she is", 10)
            print("the main page says:", await main_page.js("document.querySelector('#where p').innerText"))
            await main_page.js("document.getElementById('out').click()")
            await stage.until("document.getElementById('notice').textContent.includes('took her out')", "she did not leave when taken out", 10)
            await main_page.until("document.getElementById('where').hidden", "the main page still shows her in a meeting", 10)
            print("taken out with the button: she left, and the page says so")
        await asyncio.sleep(3)
        await main_page.until("document.getElementById('botstate').textContent.includes('is over')", "the main page does not show that the meeting ended", 20)
        times = subprocess.run(["docker", "compose", "exec", "-T", "db", "sh", "-c", f"""psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Atc "select data from timings where meeting='{mid}' order by id" """],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip().splitlines()
        for x in map(json.loads, times):
            print("  delay in ms:", {k: v for k, v in x.items() if k in ("endpoint_ms", "asr_ms", "llm_first_token_ms", "llm_first_clause_ms", "tts_first_ms", "reply_ms")})
        for t in web.get(f"/api/meetings/{mid}").json()["turns"]:
            print(f"  {t['speaker']}: {t['text']}")
    finally:
        chrome.kill()
        chrome.wait()
        site.shutdown()
        await asyncio.sleep(1)
        print("deleted:", web.delete(f"/api/meetings/{mid}").status_code == 200)


asyncio.run(main())

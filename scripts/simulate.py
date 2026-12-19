"""Plays a guest speaking in real time against a running server, and reports what a person on the call would feel.

python scripts/simulate.py                  single server on http://localhost:8080
python scripts/simulate.py --cluster        through the load balancer on https://localhost:8443
  --interrupt     the guest talks over the first answer
  --kill server   kill the server holding the call, mid-call (cluster only)
  --kill db       stop the database mid-call, start it again later
  --kill cache    stop Redis mid-call
"""
import asyncio
import json
import ssl
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx
import numpy as np
import websockets

sys.stdout.reconfigure(encoding="utf-8")  # Hindi would crash Windows when the output is saved to a file
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from standin import config
from standin.providers.speech import KokoroTTS

s = config.load()
CLUSTER = "--cluster" in sys.argv
KILL = sys.argv[sys.argv.index("--kill") + 1] if "--kill" in sys.argv else None
BASE = "https://localhost:8443" if CLUSTER else f"http://localhost:{s.port}"
H = {"X-Standin-Token": s.token}
LINES = ["Hi, when does the pilot start, and how many users are in it?",
         "And how much of the budget is left?",
         "Okay. Can you commit to moving the Jaipur launch to January twentieth?",
         "Who is paying for the office party?"]
SILENCE = np.zeros(512, "<i2").tobytes()


def docker(*a):
    subprocess.run(["docker", "compose", *a], cwd=ROOT, check=True, capture_output=True)


def tls():
    if not CLUSTER:
        return None
    pem = subprocess.run(["docker", "compose", "exec", "-T", "proxy", "cat", "/data/caddy/pki/authorities/local/root.crt"],
                         cwd=ROOT, check=True, capture_output=True, text=True).stdout
    return ssl.create_default_context(cadata=pem)  # really verifies the certificate


async def voices():
    """Guest lines in a different voice, made once and kept."""
    out, tts = [], None
    for i, line in enumerate(LINES):
        f = ROOT / "data" / f"guest{i}.npy"
        if not f.exists():
            tts = tts or KokoroTTS(s)
            x = np.frombuffer(await tts.speak(line, "am_michael"), "<i2").astype(np.float32)
            n = int(len(x) * 16 / 24)
            np.save(f, np.interp(np.arange(n) * 1.5, np.arange(len(x)), x).astype("<i2"))
        out.append(np.load(f).tobytes())
    return out


class Call:
    def __init__(self, mid, ctx):
        self.mid, self.ctx, self.id = mid, ctx, uuid.uuid4().hex
        self.ws, self.server, self.started, self.drops = None, None, False, []
        self.until, self.first, self.replied, self.clears = 0.0, None, asyncio.Event(), 0
        self.ready = asyncio.Event()

    async def run(self):
        while True:
            try:
                async with websockets.connect(BASE.replace("http", "ws", 1) + "/ws", origin=BASE, ssl=self.ctx, max_size=None) as ws:
                    await ws.send(json.dumps({"token": s.token, "meeting": self.mid, "mode": "direct", "call": self.id, "resume": self.started}))
                    self.ws = ws
                    async for m in ws:
                        self.on(m)
            except (OSError, websockets.WebSocketException):
                pass
            if self.ready.is_set():
                self.drops.append(time.time())
            self.ready.clear()
            await asyncio.sleep(0.25)

    def on(self, m):
        now = time.time()
        if isinstance(m, bytes):
            self.first = self.first or now
            self.until = max(now, self.until) + len(m) / 48000
            return
        d = json.loads(m)
        if d["type"] == "ready":
            if self.drops and self.started:
                print(f"   (back on {d.get('server')} {now - self.drops[-1]:.2f}s after the drop)")
            self.server, self.started = d.get("server"), True
            self.ready.set()
        elif d["type"] == "turn":
            print(f"   {d['speaker']}: {d['text']}")
            if d["speaker"] == s.agent:
                self.replied.set()
        elif d["type"] == "clear":
            self.clears, self.until = self.clears + 1, now
        elif d["type"] in ("timing", "error", "silent", "ignored"):
            print("  ", json.dumps({k: v for k, v in d.items() if k != "type"}))

    async def send(self, b):
        try:
            if self.ready.is_set():
                await self.ws.send(b)
        except websockets.WebSocketException:
            pass

    async def quiet(self, until, limit=60):
        t = time.time()
        while not until() and time.time() - t < limit:
            await self.send(SILENCE)
            await asyncio.sleep(0.032)

    async def say(self, pcm):
        t0 = time.time()
        for i in range(0, len(pcm), 1024):
            await self.send(pcm[i:i + 1024].ljust(1024, b"\0"))
            await asyncio.sleep(max(0, t0 + (i // 1024 + 1) * 0.032 - time.time()))
        return time.time()


async def main():
    lines, ctx = await voices(), tls()
    async with httpx.AsyncClient(base_url=BASE, headers=H, timeout=180, verify=ctx or True) as c:
        mid = (await c.post("/api/meetings", json={"title": "Orion weekly sync"})).json()["id"]
        for f in sorted((ROOT / "docs/samples").glob("*.*")):
            if f.suffix in (".md", ".eml"):
                (await c.post(f"/api/meetings/{mid}/docs", files={"file": (f.name, f.read_bytes())})).raise_for_status()
        t = time.time()
        r = await c.post(f"/api/meetings/{mid}/brief")
        r.raise_for_status()
        print(f"brief in {time.time() - t:.1f}s, reused={r.json().get('cached', False)}")
        call = Call(mid, ctx)
        task = asyncio.create_task(call.run())
        done = lambda: call.replied.is_set() and call.first and time.time() > call.until + 0.3
        await call.quiet(done)
        felt = []
        for k, pcm in enumerate(lines):
            if k == 2 and KILL:
                print(f"   *** killing {KILL}" + (f" {call.server}" if KILL == "server" else ""))
                await asyncio.to_thread(docker, "kill", {"server": call.server}.get(KILL, KILL))
                if KILL == "server":
                    call.replied.clear()
                    call.first = None
                    await call.quiet(lambda: done() and call.ready.is_set())
            call.first = None
            call.replied.clear()
            end = await call.say(pcm)
            if k == 0 and "--interrupt" in sys.argv:
                await call.quiet(lambda: call.first and time.time() - call.first > 3.5)
                print("   (guest interrupts)")
                continue
            await call.quiet(done)
            if call.first:
                felt.append(round(call.first - end, 2))
        if KILL in ("db", "cache"):
            print(f"   *** starting {KILL} again")
            await asyncio.to_thread(docker, "start", KILL)
            await asyncio.sleep(14)
        task.cancel()
        if call.ws:
            await call.ws.close()
        await asyncio.sleep(1.5)
        print(f"first sound after the guest stopped: {felt}  interruptions={call.clears}  drops={len(call.drops)}")
        m = (await c.get(f"/api/meetings/{mid}")).json()
        print(f"saved turns: {len(m['turns'])}, tokens: {m['tokens']}")
        for t in m["turns"]:
            print(f"     {t['speaker']}: {t['text']}")
        if not KILL and "--no-minutes" not in sys.argv:
            t = time.time()
            r = await c.post(f"/api/meetings/{mid}/mom")
            print(f"minutes in {time.time() - t:.1f}s (HTTP {r.status_code}):\n{json.dumps(r.json(), indent=1, ensure_ascii=False)}")
        print("status:", (await c.get("/api/status")).json())
        if KILL == "server":
            await asyncio.to_thread(docker, "up", "-d", "--no-deps", "app1", "app2")


if __name__ == "__main__":
    asyncio.run(main())

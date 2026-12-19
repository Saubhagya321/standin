"""Checks the whole path a real meeting uses, without needing a meeting. Needs: .\\cluster.ps1 -Meet

python scripts/check_meeting.py             two guests ask, answer and interrupt
python scripts/check_meeting.py --kill      also kills the server carrying the call, half way through
python scripts/check_meeting.py --kill --both   then kills the server that took over
"""
import asyncio
import json
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")  # Hindi would crash Windows when the output is saved to a file
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from standin import config, meet  # noqa: E402
from standin.providers.speech import KokoroTTS  # noqa: E402

s = config.load()
H = {"X-Standin-Token": s.token}
SAY = [("p1", "Hi Asha, when does the pilot start?", {"rush": True}),
       ("p2", "I will send the security report to everyone by Friday.", {}),
       ("p1", "Asha, please tell me everything you know about the pilot and the budget.", {"then_over": True}),
       ("p1", "Sorry, wait, stop for a second.", {"over": True}),
       ("p2", "Asha, can you approve the extra two lakh right now?", {})]


def docker(*a, text=None) -> str:
    r = subprocess.run(["docker", "compose", "--profile", "meet", *a], cwd=ROOT, input=text, capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        sys.exit(f"docker compose {' '.join(a[:4])} failed:\n{r.stderr[-1500:]}\n{r.stdout[-500:]}")
    return r.stdout


async def voices(folder: Path) -> None:
    tts, script = None, []
    for i, (who, line, extra) in enumerate(SAY):
        f = folder / f"line{i}.pcm"
        if not f.exists() or (folder / f"line{i}.txt").read_text() != line:
            tts = tts or KokoroTTS(s)
            x = np.frombuffer(await tts.speak(line, "af_bella" if who == "p1" else "am_michael"), "<i2")
            f.write_bytes(np.repeat(x, 2).astype("<i2").tobytes())  # 24 kHz to the 48 kHz a meeting uses
            (folder / f"line{i}.txt").write_text(line)
        script.append({"who": who, "file": f.name, **extra})
    (folder / "script.json").write_text(json.dumps(script))


folder = ROOT / "data" / "fake_meeting"
folder.mkdir(parents=True, exist_ok=True)
asyncio.run(voices(folder))

web = httpx.Client(base_url="https://localhost:8443", headers=H, timeout=180,
                   verify=__import__("ssl").create_default_context(cadata=docker("exec", "-T", "proxy", "cat", "/data/caddy/pki/authorities/local/root.crt")))
mid = web.post("/api/meetings", json={"title": "Bridge check"}).json()["id"]
for f in sorted((ROOT / "docs" / "samples").iterdir()):
    web.post(f"/api/meetings/{mid}/docs", files={"file": (f.name, f.read_bytes())})
web.put(f"/api/meetings/{mid}/brief", json={"brief": "The pilot starts on 12 January."})

# A bot that exists in Attendee but never opens a browser, with two guests: one is called Asha.
bot = docker("exec", "-T", "meet-api", "python", "-c", """
import django; django.setup()
from bots.models import Bot, Participant, Project, BotStates
b = Bot.objects.create(project=Project.objects.get(name='standin'), meeting_url='https://meet.google.com/aaa-aaaa-aaa', name='bridge check', state=BotStates.JOINED_RECORDING, settings={})
for u, n in (('p1', 'Priya Nair'), ('p2', 'Asha')): Participant.objects.create(bot=b, uuid=u, full_name=n)
print(b.object_id)
""").strip().splitlines()[-1]
ticket = secrets.token_urlsafe(32)
docker("exec", "-T", "app1", "python", "-c", "import sys; from standin import config, server; st = server.build_shared(config.load())['store']; "
       "st.send_bot(sys.argv[1], sys.argv[2], 'meeting'); st.name_bot(sys.argv[1], sys.argv[3])", mid, meet.digest(ticket), bot)

docker("exec", "-T", "meet-bot", "mkdir", "-p", "/tmp/fake")
for f in [*folder.glob("line*.pcm"), folder / "script.json", ROOT / "scripts" / "fake_meeting.py"]:
    docker("cp", str(f), f"meet-bot:/tmp/fake/{f.name}")

if "--kill" in sys.argv:
    def kill():
        time.sleep(22)
        for name in ("app1", "app2"):
            calls = docker("exec", "-T", name, "python", "-c", "import httpx; print(httpx.get('http://localhost:8080/healthz').json()['calls'])").strip()
            if calls != "0":
                print(f"killing {name}", flush=True)
                docker("kill", name)
                time.sleep(15)
                docker("up", "-d", name)
                if "--both" not in sys.argv:
                    return
    threading.Thread(target=kill, daemon=True).start()

p = subprocess.Popen(["docker", "compose", "--profile", "meet", "exec", "-T", "-e", "SSL_CERT_FILE=/tmp/ca.pem", "meet-bot", "python", "/tmp/fake/fake_meeting.py",
                      f"{'wss://bridge.standin.internal:8444'}/bridge/{ticket}", "/tmp/fake"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
out, err = p.communicate(timeout=400)
print(out.strip() or err[-3000:])
time.sleep(2)
m = web.get(f"/api/meetings/{mid}").json()
for t in m["turns"]:
    print(f"  {t['speaker']}: {t['text']}")
said = " ".join(t["text"] for t in m["turns"][2:] if t["speaker"] == s.agent).lower()
print("the question asked before someone else spoke:", "answered" if "12" in said or "twelfth" in said else "NOT ANSWERED")
for t in m.get("timings", []):
    print("  timing", t)
docker("exec", "-T", "meet-api", "python", "-c", "import sys, django; django.setup(); from bots.models import Bot; Bot.objects.filter(object_id=sys.argv[1]).update(state=9)", bot)
print("after the meeting:", web.get(f"/api/meetings/{mid}/bot").json())
if "--keep" not in sys.argv:
    print("deleted:", web.delete(f"/api/meetings/{mid}").status_code == 200)

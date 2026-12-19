"""A meeting without a meeting: plays recorded guests into the real bridge, using Attendee's own audio client.

Runs inside the meet-bot container, so it proves the private network, the certificate check, the ticket, the sound
format and the interruptions exactly as a real call uses them. Started by scripts/check_meeting.ps1.
"""
import json
import os
import sys
import threading
import time
from base64 import b64decode

sys.path.insert(0, "/attendee")
import django  # noqa: E402

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "attendee.settings.standin")
django.setup()
from bots.bot_controller.bot_websocket_client import BotWebsocketClient  # noqa: E402
from bots.bot_controller.realtime_audio_output_manager import RealtimeAudioOutputManager  # noqa: E402
from bots.websocket_payloads import mixed_audio_websocket_payload, per_participant_audio_websocket_payload  # noqa: E402

url, folder = sys.argv[1], sys.argv[2]
script = json.load(open(f"{folder}/script.json"))  # [{"who","file","wait","cut"}]
RATE, TICK = 48_000, 0.02
played: list[tuple[float, bool]] = []  # when sound reached the "meeting", and whether it was audible

out = RealtimeAudioOutputManager(lambda bytes, sample_rate: played.append((time.time(), any(bytes[::997]))), 0.1, RATE)


def incoming(text):
    d = json.loads(text)
    out.add_chunk(b64decode(d["data"]["chunk"]), d["data"]["sample_rate"])


ws = BotWebsocketClient(url, incoming)
ws.start()
for _ in range(100):
    if ws.connection_state == ws.CONNECTED:
        break
    time.sleep(0.1)
else:
    sys.exit(f"could not connect: {ws.connection_state}")

queue: list = []
lock = threading.Lock()


def microphone():
    """Sends sound at the speed of real life, silence included, like Chrome does."""
    size, due = int(RATE * TICK) * 2, time.time()
    while True:
        with lock:
            who, pcm = queue[0] if queue else (None, b"")
            piece = pcm[:size].ljust(size, b"\0")
            if queue:
                queue[0] = (who, pcm[size:])
                if not queue[0][1]:
                    queue.pop(0)
        for p in ("p1", "p2"):
            ws.send_async(per_participant_audio_websocket_payload(p, piece if p == who else bytes(size), RATE, 16_000, "test"))
        ws.send_async(mixed_audio_websocket_payload(piece, RATE, 16_000, "test"))
        due += TICK
        time.sleep(max(0, due - time.time()))


threading.Thread(target=microphone, daemon=True).start()


def quiet_for(s, limit=45):
    """Waits until nothing has been audible for s seconds."""
    end = time.time() + limit
    while time.time() < end:
        last = max((t for t, loud in played if loud), default=0)
        if last and time.time() - last > s:
            return
        time.sleep(0.05)


t0 = time.time()
while not any(loud for _, loud in played) and time.time() - t0 < 20:
    time.sleep(0.02)
print(json.dumps({"event": "greeting", "after_s": round(next((t for t, loud in played if loud), 0) - t0, 2)}), flush=True)
quiet_for(1.2)
for step in script:
    pcm = open(f"{folder}/{step['file']}", "rb").read()
    with lock:
        queue.append((step["who"], pcm))
    start = time.time()
    end = start + len(pcm) / 2 / RATE
    if step.get("over"):  # talking over the reply: how long until it stops?
        while time.time() < start + 4:
            time.sleep(0.02)
        last = start
        for t, loud in list(played):  # the last sound before the first real pause
            if loud and t > start:
                if t - last > 0.6:
                    break
                last = t
        print(json.dumps({"event": "interrupted", "who": step["who"], "kept_talking_s": round(last - start, 2)}), flush=True)
        quiet_for(1.5)
        continue
    while time.time() < end + 25 and not any(loud and t > end for t, loud in played):
        time.sleep(0.02)
    first = next((t for t, loud in played if loud and t > end), None)
    print(json.dumps({"event": "reply", "who": step["who"], "after_s": round(first - end, 2) if first else None}), flush=True)
    if step.get("then_over"):
        time.sleep(0.8)
        continue
    # Polite people wait out "let me check that". Someone in a rush starts talking in the gap before the answer.
    quiet_for(1.5 if step.get("rush") else 9)
ws.cleanup()

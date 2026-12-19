"""Sends the stand-in into a real Google Meet through a self-hosted Attendee bot, and carries the audio both ways.

The bot is a guest like any other: its name says it is an AI, it says so in the chat, and the host decides whether to
let it in. Nothing here hides that it is automated (see deploy/meet/open_bot.py).
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import re
import time
import unicodedata
from collections import deque
from typing import Awaitable, Callable

import httpx
import numpy as np

from .config import Settings
from .providers.speech import OUT_RATE

log = logging.getLogger("standin.meet")
STEP_S = 0.1
STEP = int(OUT_RATE * STEP_S) * 2  # Attendee plays whole tenths of a second and drops the remainder
LONGEST_S = 5 * 3600  # a ticket is worthless after this, whatever else goes wrong
OVER = {"ended", "fatal_error", "data_deleted"}
GOING = ("leaving", "post_processing")
ACTIVE = ("ready", "joining", "waiting_room", "joined_not_recording", "joined_recording", "joined_recording_paused",
          "joined_recording_permission_denied", *GOING)

_LINK = re.compile(r"(?:https://)?(meet\.google\.com/[a-z]{3}-[a-z]{4}-[a-z]{3})(?:[/?#].*)?", re.I | re.S)


def meeting_link(text: str) -> str | None:
    """Only a real Google Meet address gets through: the bot opens whatever it is given in a browser."""
    m = _LINK.fullmatch(text.strip())
    return f"https://{m[1].lower()}" if m else None


def digest(ticket: str) -> str:
    return hashlib.sha256(ticket.encode()).hexdigest()


def clean_name(name: str, s: Settings) -> str:
    """A display name is typed by a stranger and ends up in the minutes and in a prompt."""
    # Letters, digits and the marks that Indian scripts are written with. Everything else becomes a space.
    name = "".join(c if unicodedata.category(c)[0] in "LNM" or c in ".'-" else " " for c in str(name or ""))
    name = " ".join(name.split())[:40].strip()
    if not name:
        return "Guest"
    mine = {w for w in f"{s.agent} {s.owner}".lower().split() if w not in ("the", "owner")}
    return f"{name} (guest)" if mine & set(name.lower().split()) else name


class BotError(Exception):
    """The message is shown to the user."""


class Attendee:
    def __init__(self, s: Settings, client: httpx.AsyncClient | None = None):
        self.s = s
        self.http = client or httpx.AsyncClient(timeout=httpx.Timeout(15, connect=4))

    async def _call(self, method: str, path: str, body: dict | None = None, wait: float = 15):
        try:
            r = await self.http.request(method, f"{self.s.attendee_url}/api/v1{path}", json=body, timeout=httpx.Timeout(wait, connect=4),
                                        headers={"Authorization": f"Token {self.s.attendee_key}"})
        except httpx.HTTPError as e:
            log.warning("attendee did not answer %s %s: %s", method, path.partition("?")[0], type(e).__name__)
            raise BotError("The meeting bot is not answering. Check that it is running: .\\cluster.ps1 -Meet") from e
        if r.status_code >= 400:
            log.warning("attendee refused %s %s: %s %s", method, path, r.status_code, r.text[:300])
            if "oncurrent" in r.text:
                raise BotError(f"{self.s.agent} is already in another meeting, or on the way to one. Choose “Take her out” at the top of the page, then try again")
            raise BotError("The meeting bot refused the request. The server log says why")
        return r.json() if r.content else {}

    async def join(self, link: str, ticket: str) -> str:
        s, url = self.s, f"{self.s.bridge_url}/bridge/{ticket}"
        bot = await self._call("POST", "/bots", {
            "meeting_url": link,
            "bot_name": f"{s.agent} (AI assistant for {s.owner})"[:60],
            "bot_chat_message": {"to": "everyone", "message": f"Hi, I'm {s.agent}, an AI assistant attending for {s.owner}. I'm listening "
                                 f"and writing minutes for {s.owner} to review. If you'd rather I didn't, please remove me from the call."},
            "google_meet_settings": {"ui_interaction_mode": "robotic"},
            # Standin keeps the words. Nobody keeps the sound or the picture.
            "recording_settings": {"format": "none"},
            "transcription_settings": {"enabled": False},
            "automatic_leave_settings": {"only_participant_in_meeting_timeout_seconds": 120, "waiting_room_timeout_seconds": 600,
                                         "max_uptime_seconds": int(3.5 * 3600)},
            "websocket_settings": {"audio": {"url": url, "sample_rate": 16000}, "per_participant_audio": {"url": url, "sample_rate": 16000}},
        }, wait=45)  # a busy laptop can be slow to answer, and giving up early leaves a bot nobody knows about
        return bot["id"]

    async def out(self) -> list[dict]:
        """Every bot that is in a meeting or on its way, also one Standin has lost track of."""
        d = await self._call("GET", "/bots?" + "&".join(f"states={x}" for x in ACTIVE))
        return [{"bot": b["id"], "state": b["state"], "link": meeting_link(b.get("meeting_url") or "") or ""} for b in d.get("results", [])]

    async def status(self, bot_id: str) -> dict:
        b = await self._call("GET", f"/bots/{bot_id}")
        last = next((e for e in reversed(b.get("events") or []) if e.get("sub_type")), {})
        return {"state": b["state"], "why": last.get("sub_type", "")}

    async def people(self, bot_id: str) -> dict[str, str]:
        d = await self._call("GET", f"/bots/{bot_id}/participants")
        return {p["uuid"]: p.get("name") or "" for p in d.get("results", [])}

    async def leave(self, bot_id: str) -> None:
        await self._call("POST", f"/bots/{bot_id}/leave")

    async def forget(self, bot_id: str) -> None:
        await self._call("POST", f"/bots/{bot_id}/delete_data")


def explain(state: str, why: str, s: Settings) -> str:
    a = s.agent
    if state in OVER:
        for key, text in {
            "captcha": f"Google Meet would not let her join. It often refuses automated guests, and {a} does not disguise herself to get around that.",
            "denied": "The host did not let her in.", "waiting_room_timeout": "Nobody let her in within 10 minutes.",
            "login_required": "This meeting only admits people signed in to Google.", "meeting_not_found": "Google Meet does not know this link.",
            "only_participant": "Everyone else left, so she left too.",
            "max_uptime": "She left after the longest time allowed, 3.5 hours.", "before_bot_joined": "The meeting ended, or you called her back, before she got in.",
            "ui_element_not_found": "Google has changed its meeting page and she could not find the way in. The bot needs an update.",
        }.items():
            if key in why:
                return text
        return "She could not join. The server log says why." if state == "fatal_error" else "The meeting is over. Draft the minutes when you are ready."
    if state.startswith("joined"):
        return f"{a} is in the meeting."
    return {"waiting_room": f"{a} is asking to join. The host has to let her in.", "leaving": f"{a} is leaving.",
            "post_processing": f"{a} is leaving."}.get(state, f"{a} is opening the meeting.")


class Pacer:
    """Hands audio over just before it is due. Attendee cannot take back sound it has been given, so anything sent
    early would keep playing over a person who has started to talk."""

    def __init__(self, send: Callable[[str], Awaitable], lead_s: float = 0.3, clock=time.monotonic):
        self.send, self.lead, self.clock = send, lead_s, clock
        self.buf, self.due, self.wake = bytearray(), 0.0, asyncio.Event()

    async def add(self, pcm: bytes) -> None:
        self.buf += pcm
        self.wake.set()

    def clear(self) -> None:
        self.buf.clear()

    async def run(self) -> None:
        while True:
            now = self.clock()
            self.due = max(self.due, now)
            ahead = self.due - now
            if self.buf and ahead < self.lead and (len(self.buf) >= STEP or ahead < STEP_S):
                piece = bytes(self.buf[:STEP])
                del self.buf[:STEP]
                await self.send(json.dumps({"trigger": "realtime_audio.bot_output", "data": {
                    "chunk": base64.b64encode(piece.ljust(STEP, b"\0")).decode(), "sample_rate": OUT_RATE}}))
                self.due += STEP_S
            elif self.buf:
                await asyncio.sleep(0.02)
            else:
                self.wake.clear()
                await self.wake.wait()


class Voices:
    """Who said that? Everyone's microphone arrives separately as well as mixed; the loudest during a sentence said it.

    Times are the bot's own stamps on the sound, not when it arrived, so a burst after a delay is still credited correctly."""

    def __init__(self, s: Settings, people: Callable[[], Awaitable[dict[str, str]]]):
        self.s, self.people, self.now = s, people, 0.0
        self.heard: deque[tuple[float, str, float]] = deque()
        self.names: dict[str, str] = {}
        self.asked, self.asking = -1e9, None

    def add(self, who: str, pcm: bytes, at: float) -> None:
        x = np.frombuffer(pcm[: len(pcm) // 2 * 2], "<i2").astype(np.float32)
        self.heard.append((at, who, float(np.dot(x, x))))
        self.learn(who)  # as soon as someone is in the call, so their name is ready before they finish a sentence
        while at - self.heard[0][0] > 60 or len(self.heard) > 60_000:
            self.heard.popleft()

    def learn(self, uuid: str) -> None:
        if uuid not in self.names and time.monotonic() - self.asked > 5 and (not self.asking or self.asking.done()):
            self.asked, self.asking = time.monotonic(), asyncio.create_task(self.fetch())

    async def fetch(self) -> None:
        try:
            found = await self.people()
            self.names |= {u: clean_name(n, self.s) for u, n in found.items()}
        except Exception as e:
            log.warning("no names from the bot: %s", type(e).__name__)

    async def who(self, seconds: float) -> str:
        since, loud = self.now - seconds - 0.3, {}
        for t, who, energy in self.heard:
            if t >= since:
                loud[who] = loud.get(who, 0.0) + energy
        if not loud or not max(loud.values()):
            return "Guest"
        uuid = max(loud, key=loud.get)
        if uuid not in self.names:
            self.learn(uuid)
            if self.asking and not self.asking.done():
                await asyncio.wait([self.asking], timeout=1)  # an answer matters more than a name
        return self.names.get(uuid, "Guest")


async def carry(sock, session, voices: Voices, clock=time.monotonic) -> None:
    """Meeting sound into the conversation until the bot hangs up."""
    last, task = clock(), None
    try:
        while True:
            task = task or asyncio.ensure_future(sock.receive_text())
            await asyncio.wait({task}, timeout=0.2)
            if task.done():
                text, task = task.result(), None
                try:
                    msg = json.loads(text)
                    kind, data = msg["trigger"], msg["data"]
                    pcm = base64.b64decode(data["chunk"], validate=True)[:64_000]
                    at = float(data.get("timestamp_ms") or 0) / 1000
                except (ValueError, KeyError, TypeError):
                    continue
                if kind == "realtime_audio.mixed":
                    last, voices.now = clock(), at
                    await session.feed(pcm)
                elif kind == "realtime_audio.per_participant":
                    voices.add(str(data.get("participant_uuid")), pcm, at)
            # Silence has to keep flowing: it is how the end of a sentence is noticed.
            if (gap := clock() - last) > 0.3:
                last = clock()
                await session.feed(bytes(int(min(gap, 2) * 16_000) * 2))
    finally:
        if task:
            task.cancel()

"""Several providers behind one door: use the first that works, move on when one runs out, come back later.

Written as `eleven,sarvam,local`. It spends free allowances in order and ends on a model that cannot run out.
A hosted gateway would do the same for language models, but it would add a server and a network hop to every sentence,
and most of them do not carry live speech."""
from __future__ import annotations

import logging
import re
import time
from collections import Counter

import httpx

log = logging.getLogger("standin.router")
used: Counter = Counter()  # (kind, provider, unit) -> amount, shown on /metrics
_SPENT = re.compile(r"quota|credit|insufficient|billing|payment|balance", re.I)
HOUR = 3600


def rest_for(e: Exception, default: float) -> tuple[float, str]:
    """How long to leave a provider alone. Out of credit or a bad key will not fix itself in a minute."""
    r = getattr(e, "response", None) if isinstance(e, httpx.HTTPStatusError) else None
    if r is None:
        return default, type(e).__name__
    try:
        text = r.text[:2000]
    except httpx.ResponseNotRead:
        text = ""
    if r.status_code in (401, 402, 403) or _SPENT.search(text):
        return HOUR, f"HTTP {r.status_code}, out of credit or the key was refused"
    if r.status_code == 429:
        try:
            return min(max(float(r.headers.get("retry-after", default)), 1), HOUR), "HTTP 429, too many requests"
        except ValueError:
            pass
    return default, f"HTTP {r.status_code}"


class Router:
    def __init__(self, kind: str, named: list[tuple[str, object]], rest_s: float = 60, clock=time.monotonic):
        self.kind, self.named, self.rest_s, self.clock = kind, named, rest_s, clock
        self.until = {n: 0.0 for n, _ in named}

    @property
    def last(self):
        return self.named[-1][1]

    def ready(self) -> list[tuple[str, object]]:
        """The last one is always tried: it is the safety net."""
        now = self.clock()
        return [(n, p) for i, (n, p) in enumerate(self.named) if i == len(self.named) - 1 or self.until[n] <= now]

    def rest(self, name: str, e: Exception) -> None:
        secs, why = rest_for(e, self.rest_s)
        self.until[name] = self.clock() + secs
        used[self.kind, name, "failures"] += 1
        log.warning("%s: %s failed (%s), trying the next provider; back to it in %.0fs", self.kind, name, why, secs)


class Speech(Router):
    async def _call(self, method: str, amount: float, unit: str, *args):
        options = self.ready()
        for i, (name, p) in enumerate(options):
            try:
                out = await getattr(p, method)(*args)
            except Exception as e:
                if i == len(options) - 1:
                    raise
                self.rest(name, e)
                continue
            used[self.kind, name, unit] += amount
            return out

    async def transcribe(self, audio, terms=()) -> str:
        return await self._call("transcribe", len(audio) / 16_000, "seconds", audio, terms)

    async def speak(self, text: str, voice: str | None = None) -> bytes:
        return await self._call("speak", len(text), "characters", text)

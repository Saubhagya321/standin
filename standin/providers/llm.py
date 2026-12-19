"""One streaming client for every OpenAI-compatible LLM: local llama.cpp, Groq, Sarvam."""
from __future__ import annotations

import asyncio
import contextlib
import json
import re
from typing import AsyncIterator, Callable

import httpx

from ..config import Settings, for_llm
from .router import Router, used


class LLMError(Exception):
    def __init__(self, message: str, response: httpx.Response | None = None):
        super().__init__(message)
        self.response = response


class LLM:
    def __init__(self, s: Settings, client: httpx.AsyncClient | None = None):
        self.s = s
        self.http = client or httpx.AsyncClient(timeout=httpx.Timeout(60, connect=4))

    def _req(self, messages, max_tokens, temperature, stream, **kw) -> dict:
        if self.s.llm == "groq":
            max_tokens += 300  # this model thinks before it speaks, and those words count too
        body = {"model": self.s.llm_model, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "stream": stream, **self.s.llm_extra, **kw}
        if stream and self.s.llm_usage:
            body["stream_options"] = {"include_usage": True}
        headers = {"Authorization": f"Bearer {self.s.llm_key}"} if self.s.llm_key else {}
        return dict(url=f"{self.s.llm_url}/chat/completions", json=body, headers=headers)

    async def warm(self, messages: list[dict]) -> None:
        """Local model only: read the long fixed prompt before anyone asks anything."""
        if self.s.llm == "local":
            try:
                await self.http.post(**self._req(messages, 1, 0, False))
            except httpx.HTTPError:
                pass

    async def stream(self, messages: list[dict], max_tokens: int = 160, temperature: float = 0.4,
                     on_usage: Callable[[int], None] | None = None) -> AsyncIterator[str]:
        sent, got, total, reached = sum(len(m["content"]) for m in messages), 0, None, False
        try:
            async with self.http.stream("POST", **self._req(messages, max_tokens, temperature, True)) as r:
                if r.status_code != 200:
                    raise LLMError(f"LLM returned {r.status_code}: {(await r.aread())[:200]!r}", r)
                reached = True
                async for line in r.aiter_lines():
                    if not line.startswith("data:") or line.endswith("[DONE]"):
                        continue
                    d = json.loads(line[5:])
                    if d.get("usage"):
                        total = d["usage"].get("total_tokens")
                    for c in d.get("choices", []):
                        if t := (c.get("delta") or {}).get("content"):
                            got += len(t)
                            yield t
        except httpx.HTTPError as e:
            raise LLMError(f"LLM unreachable: {type(e).__name__}") from e
        finally:
            if on_usage and reached:  # a refused request cost nothing
                on_usage(total or (sent + got) // 4)

    async def complete(self, messages: list[dict], max_tokens: int = 700, temperature: float = 0.2,
                       json_mode: bool = False, tries: int = 3) -> tuple[str, int]:
        kw = {"response_format": {"type": "json_object"}} if json_mode else {}
        for attempt in range(tries):
            try:
                r = await self.http.post(**self._req(messages, max_tokens, temperature, False, **kw), timeout=180)
            except httpx.HTTPError as e:
                raise LLMError(f"LLM unreachable: {type(e).__name__}") from e
            if r.status_code == 429 or r.status_code >= 500:
                if attempt < tries - 1:
                    await asyncio.sleep(min(float(r.headers.get("retry-after", 2 ** attempt)), 20))
                continue
            if r.status_code != 200:
                raise LLMError(f"LLM returned {r.status_code}: {r.text[:200]}", r)
            d = r.json()
            return d["choices"][0]["message"]["content"] or "", (d.get("usage") or {}).get("total_tokens", 0)
        raise LLMError(f"LLM still returning {r.status_code} after {tries} tries", r)


class LLMs(Router):
    """The same interface as one LLM. It changes provider between sentences, never in the middle of one."""

    def rest(self, name: str, e: Exception) -> None:
        r = getattr(e, "response", None)
        super().rest(name, httpx.HTTPStatusError(str(e), request=r.request, response=r) if r is not None else e)

    async def warm(self, messages: list[dict]) -> None:
        for _, m in self.named:
            await m.warm(messages)

    async def stream(self, messages: list[dict], on_usage: Callable[[int], None] | None = None, **kw) -> AsyncIterator[str]:
        options = self.ready()
        for i, (name, m) in enumerate(options):
            def count(n: int, name=name) -> None:
                used["language", name, "tokens"] += n
                if on_usage:
                    on_usage(n)

            started = False
            try:
                async with contextlib.aclosing(m.stream(messages, on_usage=count, **kw)) as out:
                    async for t in out:
                        started = True
                        yield t
                return
            except LLMError as e:
                if started or i == len(options) - 1:
                    raise
                self.rest(name, e)

    async def complete(self, messages: list[dict], **kw) -> tuple[str, int]:
        options = self.ready()
        for i, (name, m) in enumerate(options):
            final = i == len(options) - 1
            try:
                text, n = await m.complete(messages, tries=3 if final else 1, **kw)
            except LLMError as e:
                if final:
                    raise
                self.rest(name, e)
                continue
            used["language", name, "tokens"] += n
            return text, n


def make_llm(s: Settings) -> LLMs:
    return LLMs("language", [(n, LLM(for_llm(s, n))) for n in s.llm.split(",")])


_END = re.compile(r"(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bRs)(?<!\bvs)([.!?…]+[\"')]?)\s")
_SOFT = re.compile(r"[,;:—]\s")


def clean(t: str) -> str:
    """Strip anything a voice should never read aloud."""
    t = re.sub(r"[*_`#]+|\[[^\]]*\]|https?://\S+", "", t)
    return re.sub(r"\s+", " ", t).strip()


async def clauses(tokens: AsyncIterator[str], first_min: int = 18) -> AsyncIterator[str]:
    """Cut the token stream into speakable pieces. The first piece is cut early, so sound starts sooner."""
    buf, first = "", True
    async for t in tokens:
        buf += t
        while True:
            m = _END.search(buf)
            if not m and first:
                m = next((x for x in _SOFT.finditer(buf) if x.start() >= first_min), None)
            if not m:
                break
            piece, buf = clean(buf[: m.end()]), buf[m.end():]
            if piece:
                first = False
                yield piece
    if rest := clean(buf):
        yield rest

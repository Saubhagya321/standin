"""One live conversation: audio in -> turn -> words -> reply -> audio out, and stop the moment someone interrupts."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from typing import Awaitable, Callable

import numpy as np

from . import agents
from .config import Settings
from .knowledge import Index, screen, words
from .providers.llm import LLM, LLMError, clauses
from .providers.speech import OUT_RATE
from .store import Store
from .turns import FRAME, RATE, Endpointer, sounds_unfinished

log = logging.getLogger("standin.session")
MAX_PIECES, MAX_WORDS = 4, 55  # a spoken answer longer than this stops being a conversation
OWED_S = 30  # a question cut off before any answer was heard is still answered within this time
BACK = "Sorry, I dropped off for a second. I'm back."
FILLERS = ["Hmm, one second.", "Let me check that.", "Okay, so..."]
# What Whisper writes when it hears a cough, a chair or music. It learned from subtitles, so it also "hears" their credits.
PHANTOMS = {"", "thank you", "thanks", "you", "bye", "bye bye", "oh", "so"}
_CREDITS = re.compile(r"thank(s| you) for watching|sous-titr|radio-canada|amara\.org|untertitel|subtitles? by|like and subscribe|^\W*(music|applause)\W*$|[♪♫]", re.I)


def made_up(text: str, voiced_ms: float) -> bool:
    plain = " ".join(re.findall(r"\w+", text.lower()))
    return not plain or bool(_CREDITS.search(text)) or (voiced_ms < 700 and plain in PHANTOMS)


class VoiceSession:
    def __init__(self, s: Settings, store: Store, mid: str, asr, tts, llm: LLM, vad, mode: str,
                 send_event: Callable[[dict], Awaitable], send_audio: Callable[[bytes], Awaitable],
                 fillers: list[bytes] = (), filler_after: float = 0.9, clock=time.monotonic,
                 who: Callable[[float], Awaitable[str]] | None = None):
        self.s, self.store, self.mid, self.asr, self.tts, self.llm = s, store, mid, asr, tts, llm
        self.vad, self.mode, self.clock = vad, mode, clock
        self.event, self.audio_out = send_event, send_audio
        self.fillers, self.filler_after, self.filler_i = list(fillers), filler_after, 0
        self.who = who  # given how long someone just spoke for, says who it was
        m = store.get(mid)
        self.title, self.tokens = m["title"], m["tokens"]
        docs = [(n, screen(t)[0]) for n, t in store.docs(mid)]  # private passages are gone from here on
        self.index = Index(docs)
        self.system = agents.system_prompt(s, self.title, m["brief"], agents.about(docs))
        self.terms = [s.agent, s.owner, *self.index.names()]
        self.known = self.index.knows() | set(words(f"{self.title} {m['brief']}"))
        self.fixed_i = 0
        self.hist = agents.History()
        self.ep = Endpointer()
        self.buf = np.zeros(0, np.float32)
        self.spec: asyncio.Task | None = None
        self.reply: asyncio.Task | None = None
        self.turn: asyncio.Task | None = None
        self.asked = self.owed = None  # (question, when): the one being answered, and one that was cut off unanswered
        self.asked_by = ""
        self.expects = False  # she ended on a question, so even "okay" is an answer
        self.alone = False  # the owner has left the computer, and she finishes the meeting by herself
        self.heard = clock()  # when anybody last made a sound
        self.telling: asyncio.Task | None = None
        self.play_end = 0.0
        self.playing: list[tuple[str, float]] = []  # (text, time it starts playing)
        self.writes: asyncio.Queue = asyncio.Queue()
        self.writer = asyncio.create_task(self._write_behind())

    # ----- saving

    def _save(self, fn, *args) -> None:
        self.writes.put_nowait((fn, args))

    async def _write_behind(self) -> None:
        """Saves in order on another thread. A slow or missing database delays the record, never the voice."""
        while True:
            fn, args = await self.writes.get()
            wait = 0.5
            while True:
                try:
                    await asyncio.to_thread(fn, *args)
                    break
                except Exception as e:
                    log.warning("saving failed (%s), retrying in %.0fs; %d waiting", type(e).__name__, wait, self.writes.qsize())
                    await asyncio.sleep(wait)
                    wait = min(wait * 2, 10)
            self.writes.task_done()

    # ----- input

    async def start(self, resume: bool = False, since: float = 0) -> None:
        earlier = await asyncio.to_thread(self.store.turns, self.mid, since) if resume else []
        if earlier:
            for t in earlier[-12:]:
                self.hist.add("assistant" if t["speaker"] == self.s.agent else "user", t["text"])
            await self._say_fixed(BACK)
            spoke = 0.0
            for t in earlier:  # was a question waiting when the other server went down?
                if t["speaker"] == self.s.agent:
                    self.owed, spoke = None, t["ts"] + len(t["text"].split()) * 0.4  # saved as she starts; people say about 2.5 words a second
                elif agents.never_mind(t["text"]):
                    self.owed = None
                elif time.time() - t["ts"] < 2 * OWED_S and (self.mode == "direct" or agents.addressed(t["text"], self.s, t["ts"] - spoke)):
                    self.owed = (t["text"], self.clock())
            self._answer_owed()
            return
        warm = asyncio.create_task(self.llm.warm([{"role": "system", "content": self.system}]))
        self.warm = warm  # keep a reference so it is not garbage collected
        await self._say_fixed(agents.intro(self.s))

    async def feed(self, pcm: bytes) -> None:
        x = np.frombuffer(pcm[: len(pcm) // 2 * 2], "<i2").astype(np.float32) / 32768
        self.buf = np.concatenate([self.buf, x])
        while len(self.buf) >= FRAME:
            frame, self.buf = self.buf[:FRAME], self.buf[FRAME:]
            for ev in self.ep.step(frame, self.vad(frame)):
                await self._on(ev)

    async def _on(self, ev: str) -> None:
        self.heard = self.clock()
        if ev == "start":
            await self.event({"type": "listening"})
        elif ev == "barge":
            if await self.interrupt():
                self.owed = self.asked
        elif ev == "pause":
            self.spec = asyncio.create_task(self._speculate(self.ep.audio()))
        elif ev == "resume":
            if self.spec:
                self.spec.cancel()
        elif ev == "end":
            voiced_ms = self.ep.voiced * FRAME / RATE * 1000
            t_silence = self.clock() - self.ep.silence * FRAME / RATE
            spec, self.spec = self.spec, None
            who = asyncio.create_task(self.who(len(self.ep.audio()) / RATE)) if self.who else None
            self.ep.finish()
            self.turn = asyncio.create_task(self._finish_turn(self.turn, spec, voiced_ms, t_silence, who))

    async def _speculate(self, audio: np.ndarray) -> tuple[str, float]:
        t = self.clock()
        text = await self.asr.transcribe(audio, self.terms)
        if sounds_unfinished(text) and self.ep.paused:
            self.ep.wait_longer(1500)
        return text, self.clock() - t

    async def _finish_turn(self, prev, spec, voiced_ms: float, t_silence: float, who=None) -> None:
        if prev:
            with contextlib.suppress(Exception):
                await prev  # keep turns in order
        t_commit = self.clock()
        try:
            text, asr_s = await spec
        except Exception as e:
            log.warning("asr failed: %s", type(e).__name__)
            await self.event({"type": "error", "message": "Could not transcribe that turn"})
            self._answer_owed()
            return
        if made_up(text, voiced_ms):
            await self.event({"type": "ignored"})
            self._answer_owed()  # it was only a cough
            return
        await self.hear(await who if who else "Guest", text, t_silence, began=t_silence - voiced_ms / 1000, timing={"endpoint_ms": (t_commit - t_silence) * 1000, "asr_ms": asr_s * 1000})

    async def hear(self, speaker: str, text: str, t0: float | None = None, timing: dict | None = None, began: float | None = None) -> None:
        """A finished utterance, spoken or typed."""
        now = self.heard = self.clock()
        speaking = now < self.play_end
        if speaking and agents.backchannel(text):
            self._save(self.store.add_turn, self.mid, speaker, text, time.time())
            await self.event({"type": "turn", "speaker": speaker, "text": text})
            return
        # From when they began to speak. Counting until the words were worked out made every follow-up too late on a busy computer.
        gap = (now if began is None else began) - self.play_end
        waiting = self.owed or (self.reply and not self.reply.done())  # "I asked you something, can you answer?"
        talk = self.mode == "direct" and (self.expects or not agents.courtesy(text))  # nobody needs a reply to "okay"
        aimed = talk or agents.addressed(text, self.s, 0 if waiting and speaker == self.asked_by else gap)
        if aimed:
            await self.interrupt()  # first, so history keeps the order things were said in
        self._save(self.store.add_turn, self.mid, speaker, text, time.time())
        self.hist.add("user", text)
        await self.event({"type": "turn", "speaker": speaker, "text": text})
        if not agents.is_question(text):
            self.known |= set(words(text))  # people can brief it mid-call
        if aimed:
            self.owed, self.asked, self.asked_by = None, (text, now), speaker
            self.reply = asyncio.create_task(self._reply(text, t0 if t0 is not None else now, timing or {}))
            return
        await self.event({"type": "silent", "reason": "not addressed"})
        if agents.never_mind(text):
            self.owed = None
        self._answer_owed()

    def _answer_owed(self) -> None:
        owed, self.owed = self.owed, None
        if owed and self.clock() - owed[1] < OWED_S:
            self.asked = owed
            self.reply = asyncio.create_task(self._reply(owed[0], self.clock(), {"owed": 1}, owed=True))

    # ----- left alone

    async def left_alone(self, alone: bool) -> None:
        """The owner walks away from the computer, or comes back. People on the call are told both times."""
        if alone != self.alone:
            self.alone, self.heard = alone, self.clock()
            self._tell("away" if alone else "back")

    def _tell(self, line: str) -> None:
        async def go():
            for _ in range(150):  # not over anybody, her own answer included, but within half a minute
                if not (self.ep.talking or self.reply and not self.reply.done()):
                    break
                await asyncio.sleep(0.2)
            await self._say_fixed(agents.fixed_lines(self.s)[line][0])

        if self.telling:
            self.telling.cancel()
        self.telling = asyncio.create_task(go())

    async def until_over(self, quiet_s: float, longest_s: float) -> None:
        """Returns when she is alone and the meeting seems to have ended. She cannot see the meeting, so silence is the sign.
        A minute before, she says so, in case people are only reading something."""
        begun, warned = self.clock(), None
        while True:
            await asyncio.sleep(min(5, quiet_s / 10))
            now = self.clock()
            if not self.alone:
                continue
            if now - self.heard >= quiet_s or now - begun >= longest_s:
                return
            if now - self.heard >= quiet_s - 60 and warned != self.heard:
                warned = self.heard
                self._tell("quiet")

    # ----- output

    async def _play(self, pcm: bytes, text: str | None) -> None:
        start = self.play_start = max(self.clock(), self.play_end)
        self.play_end = start + len(pcm) / 2 / OUT_RATE
        if text:
            self.playing.append((text, start))
        await self.audio_out(pcm)

    async def _say_fixed(self, text: str) -> None:
        self._save(self.store.add_turn, self.mid, self.s.agent, text, time.time())
        self.hist.add("assistant", text)
        await self.event({"type": "turn", "speaker": self.s.agent, "text": text})
        await self._play(await self.tts.speak(text), None)

    async def _filler(self, marks: dict) -> None:
        await asyncio.sleep(self.filler_after)
        self.filler_i += 1
        marks["filler"] = 1
        await self._play(self.fillers[self.filler_i % len(self.fillers)], None)

    async def _reply(self, text: str, t0: float, timing: dict, owed: bool = False) -> None:
        self.playing = []
        if self.tokens >= self.s.max_tokens_per_meeting:
            await self._say_fixed(f"I've reached my limit for this meeting, but I'm still taking notes for {self.s.owner}.")
            return
        verdict, unknown = agents.guard(text, self.known)
        if not self.s.guardrails and verdict not in agents.ALWAYS:
            verdict = "answer"
        if verdict != "answer":
            options = agents.fixed_lines(self.s)[verdict]
            self.fixed_i += 1
            await self._say_fixed(options[self.fixed_i % len(options)])
            data = {k: round(v) for k, v in {**timing, "reply_ms": (self.play_start - t0) * 1000, "guard": 1}.items()}
            self._save(self.store.add_timing, self.mid, data)
            await self.event({"type": "timing", "data": data, "tokens": self.tokens})
            return
        notes = self.index.search(text)
        unknown = [w for w in unknown if w != self.s.agent.lower()]  # it was being told not to guess about its own name
        msgs = self.hist.messages(self.system, notes, unknown, text if owed else "")
        sources = agents.Sources(" ".join(m["content"] for m in msgs), " ".join([self.system, *(c for _, c in notes)]), text)
        q: asyncio.Queue[str | None] = asyncio.Queue()
        marks: dict = {}
        t_llm = self.clock()
        filler = asyncio.create_task(self._filler(marks)) if self.fillers else None

        def used(n: int) -> None:
            self.tokens += n
            self._save(self.store.add_tokens, self.mid, n)

        async def tokens():
            async with contextlib.aclosing(self.llm.stream(msgs, on_usage=used)) as out:
                async for t in out:
                    marks.setdefault("llm_first_token_ms", (self.clock() - t_llm) * 1000)
                    yield t

        async def think():
            pieces = spoken = bare = 0
            source = tokens()  # closed explicitly, so stopping early also stops the model and its bill
            try:
                async for c in clauses(source):
                    marks.setdefault("llm_first_clause_ms", (self.clock() - t_llm) * 1000)
                    if self.s.guardrails and not pieces and not (c := agents.drop_yes(c, text)):
                        bare = 1  # only "yes" so far, which proves nothing; see what follows
                        continue
                    problem = agents.unsafe(c, sources, self.s.owner) if self.s.guardrails else "identity" if agents.claims_human(c) else None
                    if problem:
                        log.warning("blocked a sentence before it was spoken: %s", problem)
                        marks["blocked"] = 1
                        await q.put(agents.fixed_lines(self.s)[problem][0])
                        break
                    await q.put(c)
                    pieces, spoken = pieces + 1, spoken + len(c.split())
                    if c[-1] in ".!?" and (pieces >= MAX_PIECES or spoken >= MAX_WORDS):
                        break
                if bare and not pieces and not marks.get("blocked"):
                    await q.put(agents.fixed_lines(self.s)["status"][0])
            finally:
                q.put_nowait(None)
                await source.aclose()

        thinker = asyncio.create_task(think())
        try:
            while (c := await q.get()) is not None:
                t_tts = self.clock()
                pcm = await self.tts.speak(c)
                if filler:
                    filler.cancel()
                if "reply_ms" not in marks:
                    marks["tts_first_ms"] = (self.clock() - t_tts) * 1000
                    marks["reply_ms"] = (max(self.clock(), self.play_end) - t0) * 1000
                await self._play(pcm, c)
                await self.event({"type": "speaking", "text": c})
            await thinker
            if not self.playing:
                raise LLMError("empty reply")
            data = {k: round(v) for k, v in {**timing, **marks}.items()}
            self._save(self.store.add_timing, self.mid, data)
            await self.event({"type": "timing", "data": data, "tokens": self.tokens})
            # Stay "in progress" until playback ends, so an interruption records only what was heard.
            await asyncio.sleep(max(0.0, self.play_end - self.clock()))
            await self._commit_reply(None)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if isinstance(e, LLMError):
                log.warning("reply failed: %s", e)
            else:
                log.exception("reply crashed")
            await self._commit_reply(None)
            await self.event({"type": "error", "message": "The reply failed, see the server log"})
            with contextlib.suppress(Exception):
                await self._say_fixed(f"Sorry, I'm having trouble right now. I've noted that for {self.s.owner}.")
        finally:
            thinker.cancel()
            if filler:
                filler.cancel()

    async def _commit_reply(self, cut_at: float | None) -> None:
        said = " ".join(t for t, start in self.playing if cut_at is None or start < cut_at)
        self.playing = []
        if said:
            said += " [interrupted]" if cut_at is not None else ""
            self._save(self.store.add_turn, self.mid, self.s.agent, said, time.time())
            self.hist.add("assistant", said)
            self.expects = said.endswith("?")
            await self.event({"type": "turn", "speaker": self.s.agent, "text": said})

    async def interrupt(self) -> bool:
        """Stop talking now, and remember only the part people actually heard. True if an answer was cut off before any was."""
        now = self.clock()
        reply, self.reply = self.reply, None
        running = reply is not None and not reply.done()
        unheard = running and not any(start < now for _, start in self.playing)
        if running:
            reply.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await reply
            await self._commit_reply(now)
        if running or now < self.play_end:
            self.play_end = now
            await self.event({"type": "clear"})
        return unheard

    async def close(self) -> None:
        with contextlib.suppress(Exception):
            await self.interrupt()
        for t in (self.spec, self.turn, self.telling):
            if t:
                t.cancel()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self.writes.join(), 30)
        if n := self.writes.qsize():
            log.error("lost %d records: the database stayed down for 30s after the call", n)
        self.writer.cancel()

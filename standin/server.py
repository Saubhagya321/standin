"""HTTP and WebSocket front door."""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import itertools
import json
import logging
import secrets
import statistics
import time
import uuid
from contextlib import asynccontextmanager
from email.message import EmailMessage
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import agents, config, meet
from .knowledge import extract, screen
from .providers.llm import LLMError, make_llm
from .providers.router import used
from .session import BACK, FILLERS, VoiceSession
from .shared import DiskFiles, LocalShared, RedisShared, S3Files
from .store import PostgresStore, Store

log = logging.getLogger("standin")
WEB = Path(__file__).parent / "web"
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; worker-src 'self'; "
       "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
BACK_SOON_S = 120  # a lost connection usually comes back well within this; only then does she count the meeting as over
STAGES = ("reply_ms", "endpoint_ms", "asr_ms", "llm_first_token_ms", "llm_first_clause_ms", "tts_first_ms")


class NewMeeting(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class Brief(BaseModel):
    brief: str = Field(max_length=4000)


class Action(BaseModel):
    task: str = Field(max_length=500)
    owner: str = Field("", max_length=100)
    due: str = Field("", max_length=100)


class Mom(BaseModel):
    summary: str = Field(max_length=5000)
    decisions: list[str] = []
    action_items: list[Action] = []
    open_questions: list[str] = []


class SendBot(BaseModel):
    link: str = Field(max_length=300)
    group: bool = True  # answer only when named


TAB = "tab|"  # marks a meeting attended through a shared browser tab, not by the bot


class Full(Exception):
    """No place for this call. The code is a WebSocket close code."""


def build_shared(s: config.Settings) -> dict:
    return {"store": PostgresStore(s.database_url) if s.database_url else Store(s.data / "standin.db"),
            "shared": RedisShared(s.redis_url) if s.redis_url else LocalShared(),
            "files": S3Files(s.file_key, s.s3_url) if s.s3_url else DiskFiles(s.file_key, s.data / "files")}


def build_engines(s: config.Settings, shared=None) -> dict:
    from .providers import speech
    from .turns import SileroVAD

    voice_id = f"{s.tts}|{s.piper_voice}|{s.kokoro_voice}|{s.sarvam_voice}|{s.eleven_voice}|{s.language}"
    return {"asr": speech.make_asr(s), "tts": speech.Cached(speech.make_tts(s), shared, voice_id),
            "llm": make_llm(s), "vad": SileroVAD(config.MODELS / "silero_vad.onnx")}


def create_app(s: config.Settings | None = None, engines: dict | None = None) -> FastAPI:
    s = s or config.load()
    back = build_shared(s)
    store, shared, files = back["store"], back["shared"], back["files"]
    eng: dict = engines if engines is not None else {}
    here: set[str] = set()  # calls on this server
    bots = (engines or {}).get("bots") or (meet.Attendee(s) if s.attendee_url else None)
    drafting: set[asyncio.Task] = set()  # minutes of meetings she finished alone

    @asynccontextmanager
    async def place(mid: str, call_id: str):
        """One of this server's places, and the only live call in that meeting."""
        if len(here) >= s.max_calls:
            raise Full(4429)
        if not await shared.lease(mid, call_id):
            raise Full(4409)
        here.add(mid)

        since, leave = time.time(), asyncio.Event()

        async def keep_lease():
            for n in itertools.count(1):
                await asyncio.sleep(2)
                if float(await shared.get(f"out:{mid}") or 0) > since:  # asked on any server, acted on by the one holding the call
                    leave.set()
                if n % 5 == 0:
                    await shared.lease(mid, call_id)

        renew = asyncio.create_task(keep_lease())
        try:
            yield leave
        finally:
            renew.cancel()
            here.discard(mid)
            await shared.release(mid, call_id)

    def said(m: dict) -> list[dict]:
        """What counts for the minutes: once the stand-in has been to the real meeting, rehearsals no longer do."""
        b = store.bot(m["id"])
        return [t for t in m["turns"] if not b or t["ts"] >= b["since"]]

    @asynccontextmanager
    async def lifespan(_):
        if not eng:
            eng.update(await asyncio.to_thread(build_engines, s, shared))
            with contextlib.suppress(Exception):  # the first run of a local model is several times slower than the rest
                await getattr(eng["asr"], "last", eng["asr"]).transcribe(np.zeros(16_000, np.float32), ["warm"])
        if "fillers" not in eng:
            try:
                if hasattr(eng["tts"], "prepare"):
                    await eng["tts"].prepare([*FILLERS, *(x for xs in agents.fixed_lines(s).values() for x in xs), agents.intro(s), BACK])
                eng["fillers"] = [await eng["tts"].speak(f) for f in FILLERS]
            except Exception as e:
                log.warning("no filler phrases: %s", type(e).__name__)
                eng["fillers"] = []
        log.info("server %s ready: asr=%s tts=%s llm=%s", s.server, s.asr, s.tts, s.llm)
        if not s.guardrails:
            log.warning("STANDIN_GUARDRAILS=off: answers are not checked")
        tidy = asyncio.create_task(forget_old())
        yield
        for t in (tidy, *drafting):
            t.cancel()

    async def forget_old():
        """Old meetings are deleted for good. Data you no longer hold cannot leak."""
        while True:
            try:
                for mid in await asyncio.to_thread(store.older_than, s.keep_days):
                    await files.remove(f"{mid}/")
                    await asyncio.to_thread(store.delete, mid)
                    log.info("deleted a meeting older than %d days", s.keep_days)
            except Exception as e:
                log.warning("clean-up failed, will try again: %s", type(e).__name__)
            await asyncio.sleep(6 * 3600)

    app = FastAPI(title="Standin", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=s.hosts)  # blocks DNS rebinding

    @app.middleware("http")
    async def headers(req: Request, call_next):
        r = await call_next(req)
        r.headers["Content-Security-Policy"] = CSP
        r.headers["X-Standin-Server"] = s.server
        r.headers["X-Content-Type-Options"] = "nosniff"
        r.headers["Referrer-Policy"] = "no-referrer"
        r.headers["Cache-Control"] = "no-store"
        r.headers["Permissions-Policy"] = "microphone=(self), display-capture=(self), camera=()"
        return r

    def ok(token) -> bool:
        return isinstance(token, str) and bool(token) and hmac.compare_digest(token.encode(), s.token.encode())

    def auth(x_standin_token: str | None = Header(None), authorization: str = Header("")):
        if not ok(x_standin_token or authorization.removeprefix("Bearer ")):
            raise HTTPException(401, "Missing or wrong access token")

    async def costly(_=Depends(auth)):
        if not await shared.allow("llm", 10):
            raise HTTPException(429, "Too many drafts in one minute. Wait a moment and try again.", {"Retry-After": "60"})

    def meeting(mid: str, _=Depends(auth)) -> dict:
        m = store.get(mid)
        if not m:
            raise HTTPException(404, "No such meeting")
        return m

    @app.get("/")
    def home():
        return FileResponse(WEB / "index.html")

    @app.get("/stage")
    def stage():
        return FileResponse(WEB / "stage.html")

    @app.get("/static/{name}")
    def static(name: str):
        if name not in ("app.js", "call.js", "stage.js", "mic.js", "app.css", "stage.css"):
            raise HTTPException(404)
        return FileResponse(WEB / name)

    @app.get("/healthz")
    def healthz():
        return {"ok": bool(eng), "server": s.server, "calls": len(here), "profile": s.profile, "asr": s.asr, "tts": s.tts, "llm": s.llm, "agent": s.agent, "guardrails": s.guardrails}

    @app.get("/api/status", dependencies=[Depends(auth)])
    async def status():
        db, box = await asyncio.gather(asyncio.to_thread(store.ok), asyncio.to_thread(files.check))
        return {"server": s.server, "agent": s.agent, "owner": s.owner, "database": db, "shared": await shared.ok(), "files": box}

    @app.get("/api/meetings", dependencies=[Depends(auth)])
    def list_meetings():
        return store.meetings()

    @app.post("/api/meetings", dependencies=[Depends(auth)])
    def create(body: NewMeeting):
        return {"id": store.create(" ".join(body.title.split()) or "Untitled")}

    @app.get("/api/meetings/{mid}")
    def get(m: dict = Depends(meeting)):
        return m

    @app.delete("/api/meetings/{mid}")
    async def delete(m: dict = Depends(meeting)):
        if await shared.is_live(m["id"]):
            raise HTTPException(409, "End the live session first")
        if (b := store.bot(m["id"])) and not b["ended"]:
            raise HTTPException(409, f"Ask {s.agent} to leave the meeting first")
        await files.remove(f"{m['id']}/")
        store.delete(m["id"])
        return {"deleted": m["id"]}

    @app.post("/api/meetings/{mid}/docs")
    async def add_doc(file: UploadFile, m: dict = Depends(meeting)):
        cap = s.max_upload_mb * 1_000_000
        raw = await file.read(cap + 1)
        if len(raw) > cap:
            raise HTTPException(413, f"File is over {s.max_upload_mb} MB")
        name = Path(file.filename or "document.txt").name[:120]
        try:
            text = await asyncio.to_thread(extract, name, raw)
        except ValueError as e:
            raise HTTPException(422, str(e))
        except Exception:
            raise HTTPException(422, "That file could not be read; it may be damaged or password protected")
        await files.save(f"{m['id']}/{hashlib.sha256(raw).hexdigest()[:16]}", raw)
        await asyncio.to_thread(store.add_doc, m["id"], name, text)
        return {"name": name, "chars": len(text), **dict(zip(("private", "suspicious"), screen(text)[1:]))}

    @app.post("/api/meetings/{mid}/brief", dependencies=[Depends(costly)])
    async def brief(m: dict = Depends(meeting)):
        docs = [(n, screen(t)[0]) for n, t in store.docs(m["id"])]
        docs = [(n, t) for n, t in docs if t]
        if not docs:
            raise HTTPException(422, "Add at least one document that is not marked private")
        # Same documents, same brief: pressing the button twice should not cost twice.
        key = "brief:" + hashlib.sha256(json.dumps([s.llm_model, s.owner, m["title"], sorted(docs)]).encode()).hexdigest()
        if hit := await shared.get(key):
            store.set_brief(m["id"], hit.decode())
            return {"brief": hit.decode(), "cached": True}
        try:
            text, n = await agents.write_brief(eng["llm"], s, m["title"], docs)
        except LLMError as e:
            raise HTTPException(502, str(e))
        store.add_tokens(m["id"], n)
        store.set_brief(m["id"], text.strip())
        await shared.put(key, text.strip().encode(), 3600)
        return {"brief": text.strip()}

    @app.put("/api/meetings/{mid}/brief")
    def edit_brief(body: Brief, m: dict = Depends(meeting)):
        store.set_brief(m["id"], body.brief)
        return {"brief": body.brief}

    @app.post("/api/meetings/{mid}/mom", dependencies=[Depends(costly)])
    async def draft_mom(m: dict = Depends(meeting)):
        return await draft(m)

    async def draft(m: dict, auto: bool = False) -> dict:
        turns = said(m)
        if not any(t["speaker"] != s.agent for t in turns):
            raise HTTPException(422, "Nobody has spoken yet, so there is nothing to minute")
        try:
            mom, n = await agents.write_mom(eng["llm"], s, m["title"], turns)
        except LLMError as e:
            raise HTTPException(502, str(e))
        store.add_tokens(m["id"], n)
        mom |= {"at": time.time(), "auto": auto}
        store.set_mom(m["id"], mom, "draft")
        return mom

    def finish_alone(mid: str, wait: float) -> None:
        """The owner is not at the computer to choose Draft minutes, so it is done for them. Approving stays theirs."""
        async def go():
            for pause in (wait, 30, 120):  # tries again when the model is busy or down
                await asyncio.sleep(pause)
                try:
                    if await shared.is_live(mid):
                        return  # she reconnected, here or on the other server
                    m, b = await asyncio.to_thread(store.get, mid), await asyncio.to_thread(store.bot, mid)
                    if not m or not b:
                        return
                    old = m["mom"]
                    if old and old.get("at", 0) >= b["since"] and not (old.get("auto") and m["mom_state"] == "draft"):
                        return  # somebody already wrote or changed the minutes of this meeting
                    await draft(m, auto=True)
                    return
                except Exception as e:
                    if isinstance(e, HTTPException) and e.status_code == 422:
                        return  # nobody spoke
                    log.warning("drafting the minutes failed: %s", type(e).__name__)

        t = asyncio.create_task(go())
        drafting.add(t)
        t.add_done_callback(drafting.discard)

    @app.put("/api/meetings/{mid}/mom")
    def edit_mom(body: Mom, m: dict = Depends(meeting)):
        if not m["mom"]:
            raise HTTPException(409, "Draft the minutes first")
        mom = agents.audit(body.model_dump(), said(m), s) | {"at": time.time()}
        store.set_mom(m["id"], mom, "draft")  # any edit needs a fresh approval
        return mom

    @app.post("/api/meetings/{mid}/mom/approve")
    async def approve(m: dict = Depends(meeting)):
        if not m["mom"]:
            raise HTTPException(409, "Draft the minutes first")
        await files.save(f"{m['id']}/approved-minutes-{int(time.time())}", agents.mom_text(s, m["title"], m["mom"]).encode())
        store.set_mom(m["id"], m["mom"], "approved")
        return {"state": "approved"}

    @app.get("/api/meetings/{mid}/mom.eml")
    def eml(m: dict = Depends(meeting)):
        if m["mom_state"] != "approved":
            raise HTTPException(409, "Approve the minutes before exporting them")
        e = EmailMessage()
        e["Subject"] = "Minutes: " + " ".join(m["title"].split())
        e["X-Unsent"] = "1"  # mail apps open it as an editable draft
        e.set_content(agents.mom_text(s, m["title"], m["mom"]))
        return Response(bytes(e), media_type="message/rfc822", headers={"Content-Disposition": 'attachment; filename="minutes.eml"'})

    # ---------- the real meeting

    def attend_by_tab(mid: str, mode: str) -> float:
        """-> when this meeting began. Coming back within half an hour, after a closed tab or a crash, continues it."""
        b, now = store.bot(mid), time.time()
        if not b or b["why"] != TAB or not (t := store.turns(mid, b["started"])) or now - t[-1]["ts"] > 1800:
            store.send_bot(mid, "tab-" + uuid.uuid4().hex, mode)
            store.end_bot(mid, TAB)  # there is no bot to wait for or recall
        return store.bot(mid)["started"]

    async def bot_state(mid: str) -> dict:
        b = await asyncio.to_thread(store.bot, mid)
        if not b:
            return {"state": "none", "text": ""}
        if b["ended"]:
            state, _, why = b["why"].partition("|")
            return {"state": "over", "text": meet.explain(state, why, s)}
        st = await bots.status(b["bot"]) if b["bot"] else {"state": "joining", "why": ""}
        if st["state"] in meet.OVER:
            await asyncio.to_thread(store.end_bot, mid, f"{st['state']}|{st['why']}")  # also makes the ticket worthless
            with contextlib.suppress(meet.BotError):
                await bots.forget(b["bot"])  # names and link are not kept twice
            return {"state": "over", "text": meet.explain(st["state"], st["why"], s)}
        return {"state": "live" if st["state"].startswith("joined") else "joining", "text": meet.explain(st["state"], st["why"], s)}

    def need_bot():
        if not bots:
            raise HTTPException(409, "The meeting bot is not running. Start it with: .\\cluster.ps1 -Meet")

    @app.get("/api/meetings/{mid}/bot")
    async def bot_status(m: dict = Depends(meeting)):
        has = {"bot": bool(bots)}
        b = await asyncio.to_thread(store.bot, m["id"])
        if b and b["why"] == TAB:
            live = await shared.is_live(m["id"])
            return has | {"tab": True, "state": "live" if live else "over", "text": f"{s.agent} is in the meeting, through the tab you share." if live else meet.explain("ended", "", s)}
        if not bots:
            return has | {"state": "none", "text": ""}
        try:
            return has | await bot_state(m["id"])
        except meet.BotError as e:
            raise HTTPException(502, str(e))

    @app.post("/api/meetings/{mid}/bot", dependencies=[Depends(costly)])
    async def send_bot(body: SendBot, m: dict = Depends(meeting)):
        need_bot()
        link = meet.meeting_link(body.link)
        if not link:
            raise HTTPException(422, "Paste a Google Meet link, like https://meet.google.com/abc-defg-hij")
        mid, ticket = m["id"], secrets.token_urlsafe(32)
        try:
            if (await bot_state(mid))["state"] in ("live", "joining"):
                raise HTTPException(409, f"{s.agent} is already on the way to this meeting")
            if await shared.is_live(mid):
                raise HTTPException(409, "End the rehearsal first")
            await asyncio.to_thread(store.send_bot, mid, meet.digest(ticket), "meeting" if body.group else "direct")
            try:
                await asyncio.to_thread(store.name_bot, mid, await bots.join(link, ticket))
            except BaseException:
                await asyncio.to_thread(store.end_bot, mid, "fatal_error|")
                raise
        except meet.BotError as e:
            raise HTTPException(502, str(e))
        return {"state": "joining", "text": meet.explain("joining", "", s)}

    @app.delete("/api/meetings/{mid}/bot")
    async def recall_bot(m: dict = Depends(meeting)):
        need_bot()
        b = store.bot(m["id"])
        if not b or b["ended"] or not b["bot"]:
            raise HTTPException(409, f"{s.agent} is not in this meeting")
        try:
            await bots.leave(b["bot"])
        except meet.BotError as e:
            raise HTTPException(502, str(e))
        return {"state": "joining", "text": meet.explain("leaving", "", s)}

    @app.get("/api/where", dependencies=[Depends(auth)])
    async def where():
        """Every place she is in now: the shared tab, a rehearsal, or a meeting she joined as a guest."""
        live, names = await shared.live(), {m["id"]: m["title"] for m in await asyncio.to_thread(store.meetings)}
        places, guests, note = [], {}, ""
        for mid in names:
            b = await asyncio.to_thread(store.bot, mid)
            if b and not b["ended"]:
                guests[b["bot"]] = mid
            elif mid in live:
                places.append({"title": names[mid], "link": "", "how": "through the tab you share" if b and b["why"] == TAB else "rehearsal"})
        try:
            for b in await bots.out() if bots else []:
                how = "as a guest" if b["state"].startswith("joined") else "leaving" if b["state"] in meet.GOING else "as a guest, still trying to get in"
                places.append({"title": names.get(guests.get(b["bot"]), ""), "link": b["link"], "how": how})
        except meet.BotError as e:
            note = str(e)
        return {"places": places, "note": note}

    @app.post("/api/leave", dependencies=[Depends(auth)])
    async def leave_all():
        """Out of everything, also a bot that was started but never written down here."""
        for mid in await shared.live():
            await shared.put(f"out:{mid}", str(time.time()).encode(), 30)
        stuck = False
        try:
            for b in await bots.out() if bots else []:
                if b["state"] not in meet.GOING:
                    try:
                        await bots.leave(b["bot"])
                    except meet.BotError:
                        stuck = True
        except meet.BotError as e:
            raise HTTPException(502, str(e))
        if stuck:
            raise HTTPException(502, f"{s.agent} is still starting up and cannot be called back yet. Try again in a minute")
        return {"left": True}

    @app.websocket("/bridge/{ticket}")
    async def bridge(sock: WebSocket, ticket: str):
        """The meeting's sound. The ticket is for one meeting and stops working when that meeting ends.

        Refusals happen before the connection is accepted: the bot then waits ten seconds. Cut off after accepting, it
        reconnects at once, and a lasting problem would turn into a storm of connections."""
        b = await asyncio.to_thread(store.bot_for, meet.digest(ticket))
        if not b or sock.headers.get("origin") or time.time() - b["started"] > meet.LONGEST_S or not await shared.allow(f"bridge:{b['meeting']}", 10):
            await sock.close(4401)
            return
        mid, sess, player = b["meeting"], None, None
        try:
            async with place(mid, "bot-" + b["ticket"][:20]):
                await sock.accept()
                pacer = meet.Pacer(sock.send_text)
                voices = meet.Voices(s, lambda: bots.people(b["bot"]))

                async def ev(d: dict) -> None:
                    if d["type"] == "clear":
                        pacer.clear()

                try:
                    player = asyncio.create_task(pacer.run())
                    sess = VoiceSession(s, store, mid, eng["asr"], eng["tts"], eng["llm"], eng["vad"].clone(), b["mode"], ev, pacer.add,
                                        eng.get("fillers", []), who=voices.who)
                    await sess.start(resume=True, since=b["started"])
                    await meet.carry(sock, sess, voices)
                finally:
                    if player:
                        player.cancel()
                    if sess:
                        await sess.close()
        except Full as e:
            log.warning("no place for the meeting bot: %s", e)
            await sock.close(4429)
        except (WebSocketDisconnect, RuntimeError) as e:
            log.info("the meeting bot hung up: %s", type(e).__name__)

    @app.get("/metrics", dependencies=[Depends(auth)])
    def metrics():
        rows, out = store.timings(), []
        for k in STAGES:
            v = sorted(r[k] for r in rows if k in r)
            if v:
                p95 = v[min(len(v) - 1, int(len(v) * 0.95))]
                out += [f'standin_{k}{{quantile="0.5"}} {statistics.median(v)}', f'standin_{k}{{quantile="0.95"}} {p95}',
                        f"standin_{k}_count {len(v)}"]
        for k, name in (("guard", "fixed_replies"), ("blocked", "blocked_sentences"), ("filler", "slow_replies")):
            out.append(f"standin_recent_{name} {sum(1 for r in rows if r.get(k))}")
        out += [f'standin_provider_{unit}_total{{server="{s.server}",use="{kind}",provider="{name}"}} {round(n, 1)}' for (kind, name, unit), n in sorted(used.items())]
        out += [f"standin_recent_replies {len(rows)}", f'standin_live_calls{{server="{s.server}"}} {len(here)}', f"standin_tokens_total {sum(m['tokens'] for m in store.meetings())}"]
        return PlainTextResponse("\n".join(out) + "\n")

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        origin = sock.headers.get("origin")
        await sock.accept()
        if origin and origin not in s.origins:
            await sock.close(4403)
            return
        try:
            hello = json.loads(await asyncio.wait_for(sock.receive_text(), 5))
            if not isinstance(hello, dict) or not ok(hello.get("token")):
                await sock.close(4401)
                return
            mid = str(hello.get("meeting"))
            if not (m := store.get(mid)):
                await sock.close(4404)
                return
            if not hello.get("real") and (b := store.bot(mid)):
                if not b["ended"] or said(m):  # a rehearsal now would end up in the minutes of a meeting that really happened
                    await sock.close(4410 if b["ended"] else 4409)
                    return
                store.forget_bot(mid)  # the bot never got in, so the meeting has not begun
            async with place(mid, str(hello.get("call") or uuid.uuid4().hex)[:64]) as leave:
                call, asked = asyncio.create_task(talk(sock, mid, hello)), asyncio.create_task(leave.wait())
                try:
                    await asyncio.wait({call, asked}, return_when=asyncio.FIRST_COMPLETED)
                    if not call.done():
                        raise Full(4411)
                    await call
                finally:
                    for t in (call, asked):
                        t.cancel()
                    await asyncio.gather(call, asked, return_exceptions=True)
        except Full as e:
            await sock.close(e.args[0])
        except (WebSocketDisconnect, asyncio.TimeoutError, ValueError, RuntimeError) as e:
            log.info("socket closed: %s", type(e).__name__)
        with contextlib.suppress(Exception):
            await sock.close()

    async def talk(sock: WebSocket, mid: str, hello: dict) -> None:
        lock = asyncio.Lock()

        async def ev(d: dict) -> None:
            async with lock:
                await sock.send_text(json.dumps(d))

        async def au(b: bytes) -> None:
            async with lock:
                await sock.send_bytes(b)

        mode = "meeting" if hello.get("mode") == "meeting" else "direct"
        since = await asyncio.to_thread(attend_by_tab, mid, mode) if hello.get("real") else 0
        sess = VoiceSession(s, store, mid, eng["asr"], eng["tts"], eng["llm"], eng["vad"].clone(), mode, ev, au, eng.get("fillers", []))
        sess.alone = bool(hello.get("real") and hello.get("away"))  # reconnected; people were told before

        async def listen() -> bool:
            """-> True if the call was ended, False if the connection was lost."""
            while True:
                msg = await sock.receive()
                if msg["type"] == "websocket.disconnect":
                    return False
                if msg.get("bytes"):
                    await sess.feed(msg["bytes"][:64_000])
                elif msg.get("text"):
                    d = json.loads(msg["text"])
                    if not isinstance(d, dict):
                        continue
                    if d.get("type") == "say" and str(d.get("text", "")).strip():
                        await sess.hear("Guest", str(d["text"]).strip()[:2000])
                    elif d.get("type") == "away" and hello.get("real"):
                        await sess.left_alone(d.get("on") is True)
                    elif d.get("type") == "stop":
                        return True

        ended = False
        try:
            await ev({"type": "ready", "server": s.server})
            await sess.start(resume=bool(hello.get("resume") or since), since=since)
            hearing, over = asyncio.create_task(listen()), asyncio.create_task(sess.until_over(s.away_minutes * 60, meet.LONGEST_S))
            try:
                await asyncio.wait({hearing, over}, return_when=asyncio.FIRST_COMPLETED)
                if not hearing.done():
                    ended = True
                    raise Full(4412)
                ended = await hearing
            except asyncio.CancelledError:  # taken out from the main page
                ended = True
                raise
            finally:
                for t in (hearing, over):
                    t.cancel()
                await asyncio.gather(hearing, over, return_exceptions=True)
        finally:
            await sess.close()
            if sess.alone:  # a lost connection may come back within seconds, so that waits
                finish_alone(mid, 3 if ended else BACK_SOON_S)

    return app

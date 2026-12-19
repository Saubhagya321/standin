"""The front door, including people trying to get through it."""
import json

import pytest
from conftest import FakeASR, FakeLLM, FakeTTS, FakeVAD
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from standin.server import create_app
from standin.shared import LocalShared

MOM = json.dumps({"summary": "s", "decisions": [], "action_items": [], "open_questions": []})


@pytest.fixture
def web(settings):
    llm = FakeLLM(full=MOM)
    app = create_app(settings, {"asr": FakeASR(), "tts": FakeTTS(), "llm": llm, "vad": FakeVAD()})
    with TestClient(app) as c:
        c.llm, c.s = llm, settings
        c.headers["X-Standin-Token"] = settings.token
        c.mid = c.post("/api/meetings", json={"title": "Weekly"}).json()["id"]
        yield c


def upload(c, name, data):
    return c.post(f"/api/meetings/{c.mid}/docs", files={"file": (name, data)})


def hello(c, **kw):
    return {"token": c.s.token, "meeting": c.mid, **kw}


def test_every_private_route_needs_the_token(web):
    for route in web.app.routes:
        path = getattr(route, "path", "")
        if path.startswith("/api") or path == "/metrics":
            for method in route.methods - {"HEAD"}:
                url = path.replace("{mid}", web.mid)
                for bad in ({"X-Standin-Token": "wrong"}, {"X-Standin-Token": ""}):
                    assert web.request(method, url, headers=bad).status_code == 401, f"{method} {path}"


def test_wrong_host_is_refused(web):
    assert web.get("/healthz", headers={"Host": "evil.example"}).status_code == 400


@pytest.mark.parametrize("first,origin,code", [
    ({"token": "wrong"}, None, 4401), ({"token": None}, None, 4401), ([1, 2], None, 4401), (None, "https://evil.example", 4403)])
def test_socket_turns_strangers_away(web, first, origin, code):
    with web.websocket_connect("/ws", headers={"origin": origin} if origin else {}) as ws:
        if first is not None:
            ws.send_text(json.dumps(first))
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_text()
        assert e.value.code == code


def test_garbage_on_the_socket_does_not_crash_the_server(web):
    for junk in ("not json", "{}", "\x00" * 50):
        with web.websocket_connect("/ws") as ws:
            ws.send_text(junk)
            with pytest.raises(WebSocketDisconnect):
                ws.receive_text()
    with web.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps(hello(web)))
        ws.send_bytes(b"\x01")  # half a sample
        ws.send_text("[1]")
        assert ws.receive_json()["type"] == "ready"
    assert web.get("/healthz").json()["ok"]


def test_one_call_per_meeting(web):
    with web.websocket_connect("/ws") as a:
        a.send_text(json.dumps(hello(web, call="one")))
        assert a.receive_json()["type"] == "ready"
        with web.websocket_connect("/ws") as b:
            b.send_text(json.dumps(hello(web, call="two")))
            with pytest.raises(WebSocketDisconnect) as e:
                b.receive_text()
            assert e.value.code == 4409
        assert web.delete(f"/api/meetings/{web.mid}").status_code == 409


async def test_lease_moves_only_to_the_same_call():
    s = LocalShared()
    assert await s.lease("m", "call-1") and not await s.lease("m", "call-2") and await s.lease("m", "call-1")
    await s.release("m", "call-2")
    assert await s.is_live("m")


@pytest.mark.parametrize("name,data", [("virus.exe", b"MZ"), ("x.pdf", b"not a pdf"), ("empty.txt", b"  "), ("noext", b"hi")])
def test_bad_uploads_get_a_clear_refusal(web, name, data):
    r = upload(web, name, data)
    assert r.status_code == 422 and isinstance(r.json()["detail"], str)


def test_upload_limits_and_paths(web, settings, tmp_path):
    assert upload(web, "big.txt", b"x" * 10_000_001).status_code == 413
    assert upload(web, "../../../evil.txt", b"hello").json()["name"] == "evil.txt"
    assert not list(tmp_path.parent.glob("evil.txt"))


def test_files_are_encrypted_on_disk(web, settings):
    upload(web, "secret.txt", b"The launch code is tiger")
    blobs = [p.read_bytes() for p in (settings.data / "files").rglob("*") if p.is_file()]
    assert blobs and all(b"tiger" not in b for b in blobs)
    assert web.delete(f"/api/meetings/{web.mid}").status_code == 200
    assert not [p for p in (settings.data / "files").rglob("*") if p.is_file()]


def test_same_brief_is_paid_for_once(web):
    upload(web, "a.txt", b"Pilot in January")
    web.post(f"/api/meetings/{web.mid}/brief")
    n = web.llm.calls
    assert web.post(f"/api/meetings/{web.mid}/brief").json()["cached"] and web.llm.calls == n


def test_costly_routes_are_rate_limited(web):
    codes = [web.post(f"/api/meetings/{web.mid}/mom").status_code for _ in range(12)]
    assert 429 in codes


def test_nothing_is_exported_without_approval(web):
    url = f"/api/meetings/{web.mid}/mom"
    with web.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps(hello(web)))
        ws.send_text(json.dumps({"type": "say", "text": "We will start in January."}))
        while (m := ws.receive()) and "January" not in (m.get("text") or ""):
            pass
    assert web.get(url + ".eml").status_code == 409
    assert web.post(url).status_code == 200
    assert web.get(url + ".eml").status_code == 409
    web.post(url + "/approve")
    assert b"reviewed by Rohan" in web.get(url + ".eml").content
    web.put(url, json=json.loads(MOM))  # an edit needs a fresh approval
    assert web.get(url + ".eml").status_code == 409


def test_title_cannot_inject_mail_headers(web):
    web.mid = web.post("/api/meetings", json={"title": "Hi\r\nBcc: spy@evil.example"}).json()["id"]
    from standin.store import Store
    Store(web.s.data / "standin.db").set_mom(web.mid, json.loads(MOM), "approved")
    from email import message_from_bytes
    m = message_from_bytes(web.get(f"/api/meetings/{web.mid}/mom.eml").content)
    assert m["Bcc"] is None and "Bcc" in m["Subject"]


def test_a_full_server_says_so(web):
    web.s.max_calls = 0
    with web.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps(hello(web)))
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_text()
        assert e.value.code == 4429


def test_old_meetings_are_forgotten(settings):
    from standin.store import Store
    st = Store(settings.data / "standin.db")
    old, new = st.create("old"), st.create("new")
    st._run("UPDATE meetings SET created=created-40*86400 WHERE id=?", old)
    st.add_turn(old, "Guest", "secret")
    import time
    with TestClient(create_app(settings, {"asr": FakeASR(), "tts": FakeTTS(), "llm": FakeLLM(), "vad": FakeVAD()})):
        for _ in range(50):
            if not st.get(old):
                break
            time.sleep(0.05)
    assert st.get(old) is None and st.get(new) and st.turns(old) == []


def hang_up(web, ws):
    """As a browser does it. Leaving the `with` block alone would stop the server in the middle of hanging up."""
    import time
    ws.close()
    end = time.time() + 10
    while web.get("/healthz").json()["calls"] and time.time() < end:
        time.sleep(0.02)
    time.sleep(0.1)


def in_meeting(web, *send, drop=False, **kw):
    """Attends through a shared tab, sends these, and reads until the last thing said is written down."""
    with web.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps(hello(web, real=True, **kw)))
        while ws.receive_json()["type"] != "turn":  # her introduction
            pass
        for d in send:
            ws.send_text(json.dumps(d))
            if d["type"] == "say":
                while (m := ws.receive()) and d["text"] not in (m.get("text") or ""):
                    pass
        if drop:
            hang_up(web, ws)
        else:
            ws.send_text(json.dumps({"type": "stop"}))
            with pytest.raises(WebSocketDisconnect):
                while True:
                    ws._raise_on_close(ws.receive())


def minutes(web, wait=6.0):
    import time
    end = time.time() + wait
    while time.time() < end and not (m := web.get(f"/api/meetings/{web.mid}").json())["mom"]:
        time.sleep(0.1)
    return m


SAY, AWAY = {"type": "say", "text": "We will start in January."}, {"type": "away", "on": True}


def test_left_alone_she_drafts_the_minutes_herself(web):
    in_meeting(web, AWAY, SAY)
    m = minutes(web)
    assert m["mom"]["auto"] and m["mom_state"] == "draft"  # approving stays with the owner
    assert web.get(f"/api/meetings/{web.mid}/mom.eml").status_code == 409


@pytest.mark.parametrize("send", [[SAY], [AWAY, SAY, {"type": "away", "on": False}]])
def test_with_the_owner_there_nothing_is_drafted_unasked(web, send):
    in_meeting(web, *send)
    assert minutes(web, 4)["mom"] is None


def test_a_rehearsal_cannot_be_left_alone(web):
    with web.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps(hello(web, away=True)))
        ws.send_text(json.dumps(AWAY))
        ws.send_text(json.dumps(SAY))
        while (m := ws.receive()) and "January" not in (m.get("text") or ""):
            assert "stepped away" not in (m.get("text") or "")
    assert minutes(web, 4)["mom"] is None


def test_her_draft_replaces_the_rehearsal_but_never_what_the_owner_wrote(web):
    url = f"/api/meetings/{web.mid}/mom"
    from standin.store import Store
    Store(web.s.data / "standin.db").set_mom(web.mid, json.loads(MOM) | {"summary": "rehearsal", "at": 5}, "approved")
    in_meeting(web, AWAY, SAY)
    import time
    time.sleep(4)
    assert web.get(f"/api/meetings/{web.mid}").json()["mom"]["summary"] == "s"
    web.put(url, json=json.loads(MOM) | {"summary": "mine"})
    in_meeting(web, AWAY, SAY)  # she goes back into the same meeting
    time.sleep(4)
    assert web.get(f"/api/meetings/{web.mid}").json()["mom"]["summary"] == "mine"


def test_left_alone_in_silence_she_leaves_and_says_why(web):
    web.s.away_minutes = 0.02
    with web.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps(hello(web, real=True)))
        ws.send_text(json.dumps(SAY))
        ws.send_text(json.dumps(AWAY))
        with pytest.raises(WebSocketDisconnect) as e:
            while True:
                ws._raise_on_close(ws.receive())
        assert e.value.code == 4412
    assert minutes(web)["mom"]["auto"]


def test_a_lost_connection_waits_for_her_to_come_back(web, monkeypatch):
    monkeypatch.setattr("standin.server.BACK_SOON_S", 1.5)
    in_meeting(web, AWAY, SAY, drop=True)
    with web.websocket_connect("/ws") as ws:  # the browser reconnects and says she is still alone
        ws.send_text(json.dumps(hello(web, real=True, away=True, resume=True)))
        assert ws.receive_json()["type"] == "ready"
        assert minutes(web, 3)["mom"] is None
        hang_up(web, ws)
    assert minutes(web)["mom"]["auto"]  # this time nobody comes back


def test_taken_out_while_alone_she_still_drafts(web):
    with web.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps(hello(web, real=True)))
        for d in (AWAY, SAY):
            ws.send_text(json.dumps(d))
        while "January" not in (ws.receive().get("text") or ""):
            pass
        assert web.post("/api/leave").status_code == 200
        with pytest.raises(WebSocketDisconnect) as e:
            while True:
                ws._raise_on_close(ws.receive())
        assert e.value.code == 4411
    assert minutes(web)["mom"]["auto"]

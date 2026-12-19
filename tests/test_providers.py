"""Cloud services are checked against their documented request and response shapes, with no network and no keys."""
import base64
import json

import httpx
import numpy as np
import pytest
from conftest import FakeASR, FakeTTS

from standin import config
from standin.providers.llm import LLM, LLMError, LLMs
from standin.providers.router import Speech, used
from standin.providers.speech import ElevenASR, ElevenTTS, GroqASR, SarvamASR, SarvamTTS

AUDIO = np.zeros(1600, np.float32)


def client(fn):
    return httpx.AsyncClient(transport=httpx.MockTransport(fn))


async def test_sarvam_speech(settings):
    settings.sarvam_key = "k"

    def api(r):
        assert r.headers["api-subscription-key"] == "k" and r.url.host == "api.sarvam.ai"
        if r.url.path == "/speech-to-text":
            assert b"saaras:v4" in r.content and b'["Pune"]' in r.content and b"RIFF" in r.content
            return httpx.Response(200, json={"transcript": " नमस्ते Pune ", "language_code": "hi-IN"})
        b = json.loads(r.content)
        assert b["model"] == "bulbul:v4-flash" and b["speech_sample_rate"] == 24000
        return httpx.Response(200, json={"audios": [base64.b64encode(b"RIFF" + b"\0" * 40 + b"pcm!").decode()]})

    assert await SarvamASR(settings, client(api)).transcribe(AUDIO, ["Pune"]) == "नमस्ते Pune"
    assert await SarvamTTS(settings, client(api)).speak("hi") == b"pcm!"


async def test_eleven_speech(settings):
    settings.eleven_key = "k"

    def api(r):
        assert r.headers["xi-api-key"] == "k"
        if "speech-to-text" in r.url.path:
            assert b"scribe_v3" in r.content and r.content.count(b'name="keyterms"') == 2
            return httpx.Response(200, json={"text": "Hello"})
        assert r.url.params["output_format"] == "pcm_24000" and r.url.path.endswith("/stream")
        return httpx.Response(200, content=b"pcm!")

    assert await ElevenASR(settings, client(api)).transcribe(AUDIO, ["Pune", "Jaipur"]) == "Hello"
    assert await ElevenTTS(settings, client(api)).speak("hi") == b"pcm!"


async def test_free_credit_runs_out_and_the_next_provider_takes_over(settings):
    now, hits = [0.0], []

    def api(r):
        hits.append(r.url.host)
        if r.url.host == "api.elevenlabs.io":
            return httpx.Response(401, json={"detail": {"status": "quota_exceeded"}})
        return httpx.Response(200, json={"transcript": "from sarvam"})

    w = Speech("hearing", [("eleven", ElevenASR(settings, client(api))), ("sarvam", SarvamASR(settings, client(api))), ("local", FakeASR("from local"))], clock=lambda: now[0])
    before = used["hearing", "sarvam", "seconds"]
    assert await w.transcribe(AUDIO) == await w.transcribe(AUDIO) == "from sarvam"
    assert hits.count("api.elevenlabs.io") == 1  # an empty account is not asked again on every sentence
    assert round(used["hearing", "sarvam", "seconds"] - before, 3) == 0.2
    now[0] = 3700  # later, perhaps a new month
    await w.transcribe(AUDIO)
    assert hits.count("api.elevenlabs.io") == 2


async def test_everything_in_the_cloud_is_down(settings):
    w = Speech("hearing", [("eleven", ElevenASR(settings, client(lambda r: httpx.Response(500)))), ("sarvam", SarvamASR(settings, client(lambda r: httpx.Response(503)))),
                           ("local", FakeASR("one", "two"))])
    assert await w.transcribe(AUDIO) == "one" and await w.transcribe(AUDIO) == "two"
    assert await Speech("voice", [("sarvam", SarvamTTS(settings, client(lambda r: httpx.Response(402)))), ("piper", FakeTTS())]).speak("hi")


SSE = 'data: {"choices":[{"delta":{"content":"fine"}}]}\n\ndata: {"choices":[],"usage":{"total_tokens":9}}\n\ndata: [DONE]\n\n'


def llm_at(settings, url, fn):
    return LLM(config.replace(settings, llm_url=url), client(fn))


async def test_language_models_fail_over_before_a_word_is_said(settings):
    groq, spent = [], []

    def limited(r):
        groq.append(1)
        return httpx.Response(429, headers={"retry-after": "30"})

    m = LLMs("language", [("groq", llm_at(settings, "https://a.test", limited)), ("local", llm_at(settings, "https://b.test", lambda r: httpx.Response(200, text=SSE)))])
    for _ in range(2):
        assert [t async for t in m.stream([{"role": "user", "content": "x"}], on_usage=spent.append)] == ["fine"]
    assert len(groq) == 1 and spent == [9, 9]  # the refused request is not billed to the meeting


async def test_a_sentence_is_never_stitched_from_two_models(settings):
    class Dies:
        async def stream(self, messages, **kw):
            yield "It costs"
            raise LLMError("gone")

    m, got = LLMs("language", [("a", Dies()), ("b", Dies())]), []
    with pytest.raises(LLMError):
        async for t in m.stream([]):
            got.append(t)
    assert got == ["It costs"]


@pytest.mark.parametrize("env,expect", [
    ({"STANDIN_ASR": "eleven, sarvam", "STANDIN_TTS": "piper"}, ("eleven,sarvam,local", "piper")),
    ({"STANDIN_ASR": "local", "STANDIN_TTS": "sarvam"}, ("local", "sarvam,piper"))])
def test_the_order_comes_from_settings(monkeypatch, tmp_path, env, expect):
    monkeypatch.setattr(config, "_load_dotenv", lambda p: None)
    for k, v in {"STANDIN_PROFILE": "alpha", "STANDIN_LLM": "groq,local", "SARVAM_API_KEY": "s", "ELEVENLABS_API_KEY": "e", "GROQ_API_KEY": "g", "STANDIN_DATA": str(tmp_path), **env}.items():
        monkeypatch.setenv(k, v)
    s = config.load()
    assert (s.asr, s.tts) == expect and s.llm_model == "openai/gpt-oss-20b"
    g, l = config.for_llm(s, "groq"), config.for_llm(s, "local")
    assert g.llm_key == "g" and l.llm_key == "" and "127.0.0.1" in l.llm_url and l.llm_model == "local"
    assert "sk" not in repr(s) and "'g'" not in repr(s)


@pytest.mark.parametrize("bad", ["elevenlabs", "eleven,eleven", ","])
def test_a_typo_in_the_order_is_caught_at_the_start(monkeypatch, tmp_path, bad):
    monkeypatch.setattr(config, "_load_dotenv", lambda p: None)
    monkeypatch.setenv("STANDIN_DATA", str(tmp_path))
    monkeypatch.setenv("STANDIN_ASR", bad)
    with pytest.raises(SystemExit):
        config.load()


async def test_llm_stream_usage_and_errors(settings):
    settings.llm_url, settings.llm_key = "https://llm.test/v1", "k"
    sse = 'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\ndata: {"choices":[{"delta":{"content":"lo"}}]}\n\n' \
          'data: {"choices":[],"usage":{"total_tokens":42}}\n\ndata: [DONE]\n\n'
    used = []
    llm = LLM(settings, client(lambda r: httpx.Response(200, text=sse)))
    assert "".join([t async for t in llm.stream([{"role": "user", "content": "x"}], on_usage=used.append)]) == "Hello" and used == [42]
    with pytest.raises(LLMError):
        async for _ in LLM(settings, client(lambda r: httpx.Response(401))).stream([{"role": "user", "content": "x"}]):
            pass


async def test_llm_retries_when_rate_limited(settings):
    settings.llm_url = "https://llm.test/v1"
    n = []

    def api(r):
        n.append(1)
        if len(n) < 3:
            return httpx.Response(429, headers={"retry-after": "0"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}], "usage": {"total_tokens": 5}})

    assert await LLM(settings, client(api)).complete([{"role": "user", "content": "x"}]) == ("ok", 5)


async def test_groq_hearing_drops_what_whisper_invents(settings):
    settings.groq_key = "g"

    def api(r):
        body = r.read()
        assert r.headers["authorization"] == "Bearer g" and b"whisper-large-v3-turbo" in body and b"Asha" not in body  # noise would come back as her name
        return httpx.Response(200, json={"text": "x", "segments": [{"text": " When does it start?", "no_speech_prob": 0.01, "avg_logprob": -0.2},
                                                                    {"text": " Sajutko neshiro", "no_speech_prob": 0, "avg_logprob": -1.7}]})

    assert await GroqASR(settings, client(api)).transcribe(AUDIO, ["Pune", "Asha"]) == "When does it start?"


def test_one_groq_key_moves_the_heavy_work_and_keeps_a_way_back(monkeypatch, tmp_path):
    from standin import config
    monkeypatch.setattr(config, "_load_dotenv", lambda p: None)
    for k in ("STANDIN_ASR", "STANDIN_LLM", "STANDIN_TTS", "STANDIN_PROFILE", "STANDIN_GUARDRAILS", "GROQ_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("STANDIN_DATA", str(tmp_path))
    s = config.load()
    assert (s.asr, s.llm, s.guardrails) == ("local", "local", True)
    monkeypatch.setenv("GROQ_API_KEY", "g")
    s = config.load()
    assert (s.asr, s.llm, s.tts) == ("groq,local", "groq,local", "piper")
    monkeypatch.setenv("STANDIN_ASR", "local")
    assert config.load().asr == "local"  # your own choice wins
    monkeypatch.setenv("STANDIN_GUARDRAILS", "of")
    with pytest.raises(SystemExit):
        config.load()

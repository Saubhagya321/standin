"""Speech in and speech out. Local models cost nothing; Sarvam handles Indian languages and accents."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import re
import wave
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np

from ..config import MODELS, Settings
from .router import Speech

OUT_RATE = 24_000
SARVAM = "https://api.sarvam.ai"
ELEVEN = "https://api.elevenlabs.io/v1"
GROQ = "https://api.groq.com/openai/v1"


def to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def wav_bytes(x: np.ndarray, rate: int) -> bytes:
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(to_pcm16(x))
    return b.getvalue()


class LocalASR:
    def __init__(self, s: Settings):
        from faster_whisper import WhisperModel

        if not (MODELS / f"whisper-{s.whisper}" / "model.bin").exists():
            raise SystemExit(f"Whisper model '{s.whisper}' is missing. Run: python scripts/get_models.py {s.whisper}")
        self.model = WhisperModel(str(MODELS / f"whisper-{s.whisper}"), device="cpu", compute_type="int8", cpu_threads=4)
        self.lang = "en" if s.whisper.endswith(".en") else None
        self.pool = ThreadPoolExecutor(1)

    def _run(self, audio: np.ndarray, terms: list[str]) -> str:
        segs, _ = self.model.transcribe(audio, language=self.lang, beam_size=1, without_timestamps=True,
                                        condition_on_previous_text=False, initial_prompt=", ".join(terms) or None)
        # Whisper invents text when fed noise; these two scores expose most of it.
        return " ".join(x.text.strip() for x in segs if not (x.no_speech_prob > 0.6 and x.avg_logprob < -0.7)).strip()

    async def transcribe(self, audio: np.ndarray, terms: list[str] = ()) -> str:
        return await asyncio.get_running_loop().run_in_executor(self.pool, self._run, audio, list(terms))


class SarvamASR:
    """REST endpoint, one request per turn: billed only for speech, not for silence."""

    def __init__(self, s: Settings, client: httpx.AsyncClient | None = None):
        self.s, self.http = s, client or httpx.AsyncClient(timeout=httpx.Timeout(12, connect=4))

    async def transcribe(self, audio: np.ndarray, terms: list[str] = ()) -> str:
        r = await self.http.post(f"{SARVAM}/speech-to-text", headers={"api-subscription-key": self.s.sarvam_key},
                                 files={"file": ("turn.wav", wav_bytes(audio, 16_000), "audio/wav")},
                                 data={"model": "saaras:v4", "mode": self.s.sarvam_mode,
                                       "keyterms": json.dumps([t[:64] for t in terms][:50])})
        r.raise_for_status()
        return (r.json().get("transcript") or "").strip()


class GroqASR:
    """The large Whisper model on fast hosted hardware. It has a free allowance, and takes the heaviest work off this computer."""

    def __init__(self, s: Settings, client: httpx.AsyncClient | None = None):
        self.s, self.http = s, client or httpx.AsyncClient(timeout=httpx.Timeout(8, connect=3))

    async def transcribe(self, audio: np.ndarray, terms: list[str] = ()) -> str:
        # No name hints: on noise this model writes the hints themselves, and "Asha" out of nowhere would wake her.
        r = await self.http.post(f"{GROQ}/audio/transcriptions", headers={"Authorization": f"Bearer {self.s.groq_key}"},
                                 files={"file": ("turn.wav", wav_bytes(audio, 16_000), "audio/wav")},
                                 data={"model": "whisper-large-v3-turbo", "language": self.s.language.split("-")[0], "temperature": "0",
                                       "response_format": "verbose_json"})
        r.raise_for_status()
        d = r.json()
        if not d.get("segments"):
            return (d.get("text") or "").strip()
        # This model's no_speech_prob is always 0, even for silence, so only its own certainty helps. Made-up text scored below -0.85.
        return " ".join(x["text"].strip() for x in d["segments"] if x.get("avg_logprob", 0) > -0.9).strip()


class ElevenASR:
    def __init__(self, s: Settings, client: httpx.AsyncClient | None = None):
        self.s, self.http = s, client or httpx.AsyncClient(timeout=httpx.Timeout(12, connect=4))

    async def transcribe(self, audio: np.ndarray, terms: list[str] = ()) -> str:
        names = [re.sub(r"[<>{}\[\]\\]", "", t)[:50] for t in terms if len(t.split()) <= 5]
        r = await self.http.post(f"{ELEVEN}/speech-to-text", headers={"xi-api-key": self.s.eleven_key},
                                 files={"file": ("turn.wav", wav_bytes(audio, 16_000), "audio/wav")},
                                 data={"model_id": "scribe_v3", "tag_audio_events": "false", "keyterms": names})
        r.raise_for_status()
        return (r.json().get("text") or "").strip()


class PiperTTS:
    """Plain but very fast: about ten times quicker than Kokoro on a laptop CPU."""

    def __init__(self, s: Settings):
        import onnxruntime as ort
        from piper import PiperVoice

        path = str(MODELS / f"{s.piper_voice}.onnx")
        self.v, o = PiperVoice.load(path), ort.SessionOptions()
        # By default it takes every core and waits in a busy loop. During a video call that made the slowest sentences twice as slow.
        o.intra_op_num_threads = 4
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.v.session = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
        self.pool = ThreadPoolExecutor(1)

    def _run(self, text: str) -> bytes:
        parts = [(c.audio_float_array, c.sample_rate) for c in self.v.synthesize(text)]
        x, rate = np.concatenate([p for p, _ in parts]), parts[0][1]
        n = int(len(x) * OUT_RATE / rate)
        return to_pcm16(np.interp(np.arange(n) * rate / OUT_RATE, np.arange(len(x)), x))

    async def speak(self, text: str, voice: str | None = None) -> bytes:
        return await asyncio.get_running_loop().run_in_executor(self.pool, self._run, text)


class KokoroTTS:
    """Warmer voice, but slower than real time on a weak CPU."""

    def __init__(self, s: Settings):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        o = ort.SessionOptions()
        o.intra_op_num_threads = 4
        sess = ort.InferenceSession(str(MODELS / "kokoro-v1.0.int8.onnx"), o, providers=["CPUExecutionProvider"])
        self.k, self.voice = Kokoro.from_session(sess, str(MODELS / "voices-v1.0.bin")), s.kokoro_voice
        self.pool = ThreadPoolExecutor(1)

    def _run(self, text: str, voice: str | None) -> bytes:
        x, _ = self.k.create(text, voice=voice or self.voice, speed=1.05, lang="en-us")
        return to_pcm16(x)

    async def speak(self, text: str, voice: str | None = None) -> bytes:
        return await asyncio.get_running_loop().run_in_executor(self.pool, self._run, text, voice)


class SarvamTTS:
    def __init__(self, s: Settings, client: httpx.AsyncClient | None = None):
        self.s, self.http = s, client or httpx.AsyncClient(timeout=httpx.Timeout(12, connect=4))

    async def speak(self, text: str, voice: str | None = None) -> bytes:
        r = await self.http.post(f"{SARVAM}/text-to-speech", headers={"api-subscription-key": self.s.sarvam_key}, json={
            "text": text[:2500], "language_code": self.s.language, "model": "bulbul:v4-flash",
            "speaker": voice or self.s.sarvam_voice, "speech_sample_rate": OUT_RATE, "output_audio_codec": "linear16"})
        r.raise_for_status()
        raw = base64.b64decode(r.json()["audios"][0])
        return raw[44:] if raw[:4] == b"RIFF" else raw


class ElevenTTS:
    def __init__(self, s: Settings, client: httpx.AsyncClient | None = None):
        self.s, self.http = s, client or httpx.AsyncClient(timeout=httpx.Timeout(12, connect=4))

    async def speak(self, text: str, voice: str | None = None) -> bytes:
        r = await self.http.post(f"{ELEVEN}/text-to-speech/{voice or self.s.eleven_voice}/stream", params={"output_format": "pcm_24000"},
                                 headers={"xi-api-key": self.s.eleven_key}, json={"text": text, "model_id": self.s.eleven_model})
        r.raise_for_status()
        return r.content


ASR = {"local": LocalASR, "groq": GroqASR, "sarvam": SarvamASR, "eleven": ElevenASR}
TTS = {"piper": PiperTTS, "kokoro": KokoroTTS, "sarvam": SarvamTTS, "eleven": ElevenTTS}


def make_asr(s: Settings) -> Speech:
    return Speech("hearing", [(n, ASR[n](s)) for n in s.asr.split(",")])


def make_tts(s: Settings) -> Speech:
    # A longer rest than for hearing: people notice a voice that keeps changing.
    return Speech("voice", [(n, TTS[n](s)) for n in s.tts.split(",")], rest_s=600)


class Cached:
    """Remembers short fixed phrases, so replies that need no thinking start at once and paid voices bill them once."""

    def __init__(self, tts, shared=None, name: str = ""):
        self.tts, self.keep, self.shared, self.name = tts, {}, shared, name

    async def prepare(self, phrases: list[str]) -> None:
        for p in phrases:
            key = "voice:" + hashlib.sha256(f"{self.name}|{p}".encode()).hexdigest()
            pcm = await self.shared.get(key) if self.shared else None
            if not pcm:
                pcm = await self.tts.speak(p)
                if self.shared:
                    await self.shared.put(key, pcm, 7 * 86400)
            self.keep[p] = pcm

    async def speak(self, text: str, voice: str | None = None) -> bytes:
        return self.keep.get(text) or await self.tts.speak(text, voice)

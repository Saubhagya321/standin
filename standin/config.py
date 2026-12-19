"""All settings in one place. Values come from the environment or a local .env file."""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field, replace
from pathlib import Path

from cryptography.fernet import Fernet

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
DATA = ROOT / "data"


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# Every LLM here speaks the OpenAI chat-completions dialect, so one client covers all of them.
LLM_PRESETS = {
    "local": dict(url="http://127.0.0.1:8081/v1", model="local", key_env=None, extra={"cache_prompt": True}, usage=True),
    "groq": dict(url="https://api.groq.com/openai/v1", model="openai/gpt-oss-20b", key_env="GROQ_API_KEY",
                 extra={"reasoning_effort": "low"}, usage=True),
    "sarvam": dict(url="https://api.sarvam.ai/v2", model="sarvam-105b-conversations", key_env="SARVAM_API_KEY",
                   extra={}, usage=False),
}
# alpha = costs nothing. pro = paid, Indian voices and languages.
PROFILES = {
    "alpha": dict(asr="local", tts="piper", llm="local"),
    "pro": dict(asr="sarvam", tts="sarvam", llm="sarvam"),
}


ASR, TTS = ("local", "groq", "sarvam", "eleven"), ("piper", "kokoro", "sarvam", "eleven")
KEYS = {"sarvam": "SARVAM_API_KEY", "eleven": "ELEVENLABS_API_KEY", "groq": "GROQ_API_KEY"}


@dataclass
class Settings:
    profile: str = "alpha"
    asr: str = "local"
    tts: str = "piper"
    llm: str = "local"
    owner: str = "the owner"
    agent: str = "Asha"
    host: str = "127.0.0.1"
    port: int = 8080
    whisper: str = "base.en"
    kokoro_voice: str = "af_heart"
    piper_voice: str = "en_US-lessac-medium"
    sarvam_voice: str = "simran_en_customer"
    sarvam_mode: str = "transcribe"
    eleven_voice: str = "JBFqnCBsd6RMkjVDRZzb"
    eleven_model: str = "eleven_flash_v2_5"
    language: str = "en-IN"
    sarvam_key: str = field(default="", repr=False)
    eleven_key: str = field(default="", repr=False)
    groq_key: str = field(default="", repr=False)
    local_llm_url: str = LLM_PRESETS["local"]["url"]
    local_llm_key: str = field(default="", repr=False)
    llm_key: str = field(default="", repr=False)
    llm_url: str = ""
    llm_model: str = ""
    llm_extra: dict = field(default_factory=dict)
    llm_usage: bool = True
    token: str = field(default="", repr=False)
    guardrails: bool = True  # off: she may agree to things and say what is not in the notes
    max_tokens_per_meeting: int = 60_000
    max_upload_mb: int = 10
    max_calls: int = 2  # per server; more than this and everyone gets slow answers
    keep_days: int = 30
    away_minutes: float = 10  # left alone in a meeting, she leaves after this long without a sound
    data: Path = DATA
    server: str = "one"
    hosts: list = field(default_factory=lambda: ["127.0.0.1", "localhost"])
    origins: list = field(default_factory=list)
    database_url: str = field(default="", repr=False)
    redis_url: str = field(default="", repr=False)
    s3_url: str = ""
    attendee_url: str = ""  # empty means the meeting bot is not installed
    attendee_key: str = field(default="", repr=False)
    bridge_url: str = ""
    file_key: bytes = field(default=b"", repr=False)


def for_llm(s: Settings, name: str) -> Settings:
    """The settings for one language model in the list. A model chosen by hand applies to the first in the list."""
    p = LLM_PRESETS[name]
    model = s.llm_model if s.llm_model and name == s.llm.split(",")[0] else p["model"]
    return replace(s, llm=name, llm_url=s.local_llm_url if name == "local" else p["url"], llm_model=model, llm_extra=p["extra"],
                   llm_usage=p["usage"], llm_key={"groq": s.groq_key, "sarvam": s.sarvam_key, "local": s.local_llm_key}[name])


def load() -> Settings:
    _load_dotenv(ROOT / ".env")
    def env(key: str, default=None):
        return os.environ.get(key) or default  # docker compose passes unset values as empty strings

    profile = env("STANDIN_PROFILE", "alpha")
    if profile not in PROFILES:
        raise SystemExit(f"STANDIN_PROFILE must be one of {list(PROFILES)}, got {profile!r}")
    base = PROFILES[profile]
    if profile == "alpha" and env("GROQ_API_KEY"):  # still free: the two heavy jobs leave this computer, and come back if Groq fails
        base = {**base, "asr": "groq,local", "llm": "groq,local"}
    s = Settings(profile=profile)
    s.asr, s.tts, s.llm = (env(f"STANDIN_{k.upper()}", base[k]) for k in ("asr", "tts", "llm"))
    for name, known in (("asr", ASR), ("tts", TTS), ("llm", tuple(LLM_PRESETS))):
        order = [x.strip() for x in getattr(s, name).split(",") if x.strip()]
        if not order or len(set(order)) < len(order) or any(x not in known for x in order):
            raise SystemExit(f"STANDIN_{name.upper()} must list some of {', '.join(known)}, in the order to try them")
        setattr(s, name, ",".join(order))
    # Speech always ends on a model that runs here. A plainer voice beats silence in the middle of a meeting.
    if "local" not in s.asr.split(","):
        s.asr += ",local"
    if not {"piper", "kokoro"} & set(s.tts.split(",")):
        s.tts += ",piper"
    s.owner = env("STANDIN_OWNER", s.owner)
    s.agent = env("STANDIN_AGENT", s.agent)
    s.port = int(env("STANDIN_PORT", s.port))
    s.whisper = env("STANDIN_WHISPER", s.whisper)
    s.kokoro_voice = env("STANDIN_KOKORO_VOICE", s.kokoro_voice)
    s.piper_voice = env("STANDIN_PIPER_VOICE", s.piper_voice)
    s.sarvam_voice = env("STANDIN_SARVAM_VOICE", s.sarvam_voice)
    s.sarvam_mode = env("STANDIN_SARVAM_MODE", s.sarvam_mode)
    s.eleven_voice = env("STANDIN_ELEVEN_VOICE", s.eleven_voice)
    s.eleven_key = env("ELEVENLABS_API_KEY", "")
    s.language = env("STANDIN_LANGUAGE", s.language)
    checks = env("STANDIN_GUARDRAILS", "on").strip().lower()
    if checks not in ("on", "off"):  # a typo must not switch them off, or leave you thinking they are off
        raise SystemExit(f"STANDIN_GUARDRAILS must be on or off, got {checks!r}")
    s.guardrails = checks == "on"
    s.max_tokens_per_meeting = int(env("STANDIN_MAX_TOKENS", s.max_tokens_per_meeting))
    s.max_calls = int(env("STANDIN_MAX_CALLS", s.max_calls))
    s.keep_days = int(env("STANDIN_KEEP_DAYS", s.keep_days))
    s.away_minutes = float(env("STANDIN_AWAY_MINUTES", s.away_minutes))
    if s.away_minutes < 2:  # she warns people a minute before she goes
        raise SystemExit("STANDIN_AWAY_MINUTES must be 2 or more")
    s.data = Path(env("STANDIN_DATA", str(DATA)))
    s.sarvam_key = env("SARVAM_API_KEY", "")

    s.host = env("STANDIN_BIND", s.host)
    s.server = env("STANDIN_SERVER", s.server)
    s.hosts = env("STANDIN_HOSTS", ",".join(s.hosts)).split(",")
    s.origins = env("STANDIN_ORIGINS", f"http://localhost:{s.port},http://127.0.0.1:{s.port}").split(",")
    s.database_url, s.redis_url, s.s3_url = env("DATABASE_URL", ""), env("REDIS_URL", ""), env("S3_URL", "")
    s.attendee_key, s.bridge_url = env("ATTENDEE_KEY", ""), env("STANDIN_BRIDGE_URL", "")
    s.attendee_url = env("ATTENDEE_URL", "") if s.bridge_url else ""  # the bot needs a way to call back, which only the cluster has

    s.groq_key = env("GROQ_API_KEY", "")
    s.local_llm_url = env("STANDIN_LOCAL_LLM_URL", LLM_PRESETS["local"]["url"])
    s.local_llm_key = env("LOCAL_LLM_KEY", "")
    s.llm_model = env("STANDIN_LLM_MODEL", "")
    missing = {KEYS[x] for x in f"{s.asr},{s.tts},{s.llm}".split(",") if x in KEYS and not env(KEYS[x])}
    if missing:
        raise SystemExit(f"Profile '{profile}' needs {', '.join(sorted(missing))} in .env")
    first = for_llm(s, s.llm.split(",")[0])
    s.llm_model = first.llm_model

    s.data.mkdir(parents=True, exist_ok=True)
    token_file = s.data / "access_token"
    if env("STANDIN_TOKEN"):
        s.token = env("STANDIN_TOKEN")
    else:
        if not token_file.exists():
            token_file.write_text(secrets.token_urlsafe(32))
        s.token = token_file.read_text().strip()
    key_file = s.data / "file_key"
    if env("STANDIN_FILE_KEY"):
        s.file_key = env("STANDIN_FILE_KEY").encode()
    else:
        if not key_file.exists():
            key_file.write_bytes(Fernet.generate_key())
        s.file_key = key_file.read_bytes().strip()
    return s

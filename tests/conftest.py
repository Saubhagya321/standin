import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest
from cryptography.fernet import Fernet

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standin.config import Settings


class FakeASR:
    def __init__(self, *texts):
        self.texts = list(texts)

    async def transcribe(self, audio, terms=()):
        return self.texts.pop(0)


class FakeTTS:
    """One second of sound per phrase."""

    async def speak(self, text, voice=None):
        return b"\1\0" * 24_000


class FakeLLM:
    def __init__(self, reply="Sure thing.", delay=0.0, full="{}"):
        self.reply, self.delay, self.full, self.calls, self.closed = reply, delay, full, 0, False

    async def warm(self, messages):
        pass

    async def stream(self, messages, on_usage=None, **kw):
        self.calls += 1
        self.last = messages
        try:
            for w in self.reply.split(" "):
                await asyncio.sleep(self.delay)
                yield w + " "
        finally:
            self.closed = True
            if on_usage:
                on_usage(50)

    async def complete(self, messages, **kw):
        self.calls += 1
        self.last = messages
        return self.full, 10


class FakeVAD:
    """Loud means speech."""

    def clone(self):
        return self

    def __call__(self, frame):
        return 1.0 if np.abs(frame).max() > 0.1 else 0.0


@pytest.fixture
def settings(tmp_path):
    return Settings(owner="Rohan", agent="Asha", token="t" * 40, data=tmp_path, file_key=Fernet.generate_key(),
                    origins=["http://localhost:8080"], hosts=["localhost", "testserver"], llm_model="fake")

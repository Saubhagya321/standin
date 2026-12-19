"""Who is talking, and have they finished? Voice activity detection plus turn endpointing."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

RATE = 16_000
FRAME = 512  # samples; Silero's fixed window at 16 kHz
FRAME_MS = FRAME * 1000 / RATE


class SileroVAD:
    def __init__(self, path: Path):
        import onnxruntime as ort

        o = ort.SessionOptions()
        o.inter_op_num_threads = o.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        self.reset()

    def clone(self) -> "SileroVAD":
        """Share the loaded weights, keep separate stream state."""
        v = object.__new__(SileroVAD)
        v.sess = self.sess
        v.reset()
        return v

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), np.float32)
        self.ctx = np.zeros(64, np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self.ctx, frame])[None]
        out, self.state = self.sess.run(None, {"input": x, "state": self.state, "sr": np.array(RATE, np.int64)})
        self.ctx = x[0, -64:]
        return float(out[0][0])


class Endpointer:
    """Turns a stream of speech probabilities into events.

    start  : someone began talking
    barge  : they have talked long enough that it is an interruption, not an "mm-hm"
    pause  : short silence; begin transcribing now, in case this is the end
    resume : they carried on, throw that transcription away
    end    : they are done
    """

    def __init__(self, on=0.5, off=0.35, start_ms=96, barge_ms=320, pause_ms=256, end_ms=640, preroll_ms=320, max_s=28):
        self.on, self.off = on, off
        self.n_start, self.n_barge = round(start_ms / FRAME_MS), round(barge_ms / FRAME_MS)
        self.n_pause, self.default_end = round(pause_ms / FRAME_MS), round(end_ms / FRAME_MS)
        self.n_pre, self.n_max = round(preroll_ms / FRAME_MS), round(max_s * 1000 / FRAME_MS)
        self.n_end = self.default_end
        self._idle()

    def _idle(self) -> None:
        self.talking = False
        self.run = self.silence = self.voiced = 0
        self.barged = self.paused = False
        self.frames: list[np.ndarray] = []
        self.n_end = self.default_end

    def wait_longer(self, ms: int) -> None:
        self.n_end = max(self.n_end, round(ms / FRAME_MS))

    def audio(self) -> np.ndarray:
        return np.concatenate(self.frames) if self.frames else np.zeros(0, np.float32)

    def step(self, frame: np.ndarray, prob: float) -> list[str]:
        ev: list[str] = []
        self.frames.append(frame)
        if not self.talking:
            self.run = self.run + 1 if prob >= self.on else 0
            if self.run >= self.n_start:
                self.talking, self.voiced = True, self.run
                ev.append("start")
            else:
                self.frames = self.frames[-self.n_pre:]
            return ev
        if prob >= (self.on if self.silence else self.off):
            if self.paused:
                ev.append("resume")
            self.silence, self.paused = 0, False
            self.n_end = self.default_end
            self.voiced += 1
            if self.voiced >= self.n_barge and not self.barged:
                self.barged = True
                ev.append("barge")
        else:
            self.silence += 1
            if self.silence == self.n_pause:
                self.paused = True
                ev.append("pause")
        if self.silence >= self.n_end or len(self.frames) >= self.n_max:
            if not self.paused:
                ev.append("pause")
            ev.append("end")
        return ev

    def finish(self) -> None:
        self._idle()


_DANGLING = re.compile(r"\b(and|but|so|or|because|if|the|a|an|to|of|for|with|that|which|um|uh|like|is|are|my|our|i)[,.…]*$", re.I)


def sounds_unfinished(text: str) -> bool:
    t = text.strip()
    return bool(t) and (t.endswith((",", "...", "…", "-")) or bool(_DANGLING.search(t)))

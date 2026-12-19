"""How well does each transcriber hear? Same sentences: clean, noisy, Hindi and mixed. Cloud ones run if their key is in .env.

The voices are synthetic, so real people on real microphones will score worse than this."""
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")  # Hindi would crash Windows when the output is saved to a file
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from standin import config
from standin.providers.speech import ElevenASR, KokoroTTS, LocalASR, SarvamASR

TERMS = ["Asha", "Rohan", "Orion", "Pune", "Jaipur", "Nimbus", "Labs", "Kulkarni", "Meera"]
EN = [("When does the pilot start, and how many users are in it?", None),
      ("Mr. Kulkarni in Pune wants the Nimbus Labs invoice before Friday.", None),
      ("Can we move the Jaipur launch from February ninth to January twentieth?", "can we move the jaipur launch from february 9th to january 20th")]
HI = [("पायलट कब शुरू होगा और उसमें कितने लोग होंगे?", None), ("बजट में से कितना पैसा बचा है?", None)]
MIX = [("Rohan ने बोला था कि Jaipur launch February में होगा.", None), ("Budget approve हो गया है या अभी pending है?", None)]


def norm(t):
    return re.sub(r"[^\wऀ-ॿ ]+", " ", t.lower()).split()


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, b in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a != b))
    return d[-1] / len(r)


def noisy(x, snr_db, rng):
    """Babble-like noise: several shifted copies of other speech would be ideal; shaped noise is close enough to hurt."""
    n = np.convolve(rng.standard_normal(len(x) + 40), np.ones(40) / 40, "valid")[: len(x)]
    n *= np.sqrt((x**2).mean() / (n**2).mean() / 10 ** (snr_db / 10))
    return np.clip(x + n, -1, 1).astype(np.float32)


async def main():
    s = config.load()
    k = KokoroTTS(s).k

    def voice(t, lang):
        x, _ = k.create(t, voice="hm_omega" if lang == "hi" else "am_michael", lang="hi" if lang == "hi" else "en-us")
        n = int(len(x) * 16 / 24)
        return np.interp(np.arange(n) * 1.5, np.arange(len(x)), x).astype(np.float32)

    rng = np.random.default_rng(1)
    clean = [(r or t, voice(t, "en")) for t, r in EN]
    sets = {"English, clean": clean, "English, noisy room": [(r, noisy(x, 5, rng)) for r, x in clean],
            "English, very noisy": [(r, noisy(x, -3, rng)) for r, x in clean],
            "Hindi": [(t, voice(t, "hi")) for t, _ in HI], "Hindi and English mixed": [(t, voice(t, "hi")) for t, _ in MIX]}
    engines = {}
    for w in ("base.en", "small"):
        s.whisper = w
        engines[f"Whisper {w}"] = LocalASR(s)
    if s.sarvam_key:
        engines["Sarvam saaras:v4"] = SarvamASR(s)
    if s.eleven_key:
        engines["ElevenLabs scribe_v3"] = ElevenASR(s)
    out = []
    for name, e in engines.items():
        await e.transcribe(np.zeros(16000, np.float32), [])
        for kind, items in sets.items():
            errs, secs, heard = [], [], []
            for ref, x in items:
                t = time.time()
                try:
                    h = await e.transcribe(x, TERMS)
                except Exception as ex:
                    h = f"(failed: {type(ex).__name__})"
                secs.append(time.time() - t)
                errs.append(wer(ref, h))
                heard.append((ref, h))
            out.append({"engine": name, "kind": kind, "wer": round(100 * float(np.mean(errs))), "seconds": round(float(np.mean(secs)), 2), "heard": heard})
            print(f"{name:22} {kind:26} wrong words {out[-1]['wer']:4}%  {out[-1]['seconds']}s")
            for ref, h in heard:
                if wer(ref, h) > 0.2:
                    print(f"      said:  {ref}\n      heard: {h}")
    (ROOT / "docs/hearing.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


asyncio.run(main())

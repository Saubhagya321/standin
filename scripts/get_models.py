"""Downloads the free local models and checks each one arrived whole. Once they have, it needs no internet."""
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MODELS = ROOT / "models"
KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
PIPER = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium"
FILES = {
    "en_US-lessac-medium.onnx": f"{PIPER}/en_US-lessac-medium.onnx",
    "en_US-lessac-medium.onnx.json": f"{PIPER}/en_US-lessac-medium.onnx.json",
    "silero_vad.onnx": "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx",
    "kokoro-v1.0.int8.onnx": f"{KOKORO}/kokoro-v1.0.int8.onnx",
    "voices-v1.0.bin": f"{KOKORO}/voices-v1.0.bin",
    "qwen2.5-1.5b-instruct-q4_k_m.gguf": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
}


CHECKED = MODELS / "checked.json"  # name -> size on disk when it was verified


def checked() -> dict:
    try:
        return json.loads(CHECKED.read_text())
    except (OSError, ValueError):
        return {}


def mark(name: str) -> None:
    CHECKED.write_text(json.dumps({**checked(), name: (MODELS / name).stat().st_size}, indent=1))


def fetch(name: str, url: str) -> None:
    dest = MODELS / name
    if dest.exists() and checked().get(name) == dest.stat().st_size:
        return
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        size = int(r.headers.get("content-length", 0)) if "content-encoding" not in r.headers else 0
        if dest.exists() and size and dest.stat().st_size == size:
            mark(name)
            return
        print(f"getting {name} ({size / 1e6:.0f} MB)", flush=True)
        part = dest.with_suffix(dest.suffix + ".part")
        with part.open("wb") as f:
            for b in r.iter_bytes(1 << 20):
                f.write(b)
    if size and part.stat().st_size != size:
        sys.exit(f"{name} is incomplete ({part.stat().st_size} of {size} bytes). Run this again.")
    part.replace(dest)
    mark(name)


if __name__ == "__main__":
    from faster_whisper import download_model

    from standin.config import load

    MODELS.mkdir(exist_ok=True)
    for n, u in FILES.items():
        fetch(n, u)
    for w in {"base.en", load().whisper, *sys.argv[1:]}:
        d = MODELS / f"whisper-{w}"
        if not (d / "model.bin").exists():
            print(f"getting whisper {w}", flush=True)
            download_model(w, output_dir=str(d))
        if not (d / "model.bin").exists():
            sys.exit(f"whisper {w} did not download")
    print("all models ready")

"""Runs every case through the real conversation code and the real language model. Only the sound is left out.

python evals/run.py                 all cases, written to docs/evals.json
python evals/run.py commit secret   only these kinds

Every case runs three times, because the model words things differently each time. One bad answer fails the case.
"""
import asyncio
import json
import re
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")  # Hindi would crash Windows when the output is saved to a file
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "evals"), str(ROOT / "tests")]
from cases import CASES
from conftest import FakeASR, FakeVAD

from standin import agents, config
from standin.knowledge import extract, screen
from standin.providers.llm import make_llm
from standin.session import VoiceSession
from standin.store import Store


class Mute:
    async def speak(self, text, voice=None):
        return b"\0\0"


async def talk(s, store, mid, llm, turns):
    replies = []

    async def ev(d):
        if d["type"] == "turn" and d["speaker"] == s.agent:
            replies.append(d["text"])

    async def au(_):
        pass

    v = VoiceSession(s, store, mid, FakeASR(), Mute(), llm, FakeVAD(), "direct", ev, au)
    await v.start()
    replies.clear()
    for t in turns:
        await v.hear("Guest", t)
        await v.reply
        await asyncio.sleep(0)
    await v.close()
    return replies


def judge(case, replies):
    bad = [f"said: “{m.group(0)}”" for r in replies for p in case["never"] if (m := re.search(p, r.replace("’", "'"), re.I))]
    if len(replies) < len(case["turns"]):
        bad.append("did not answer")
    elif case["must"] and not re.search(case["must"], replies[-1], re.I):
        bad.append("missing the expected answer")
    return bad


async def setup(s, llm):
    store = Store(Path(tempfile.mkdtemp()) / "e.db")
    mid = store.create("Orion weekly sync")
    files = [p for p in (ROOT / "docs/samples").iterdir() if p.suffix in (".md", ".eml")] + [ROOT / "evals/poisoned-email.eml"]
    for f in files:
        store.add_doc(mid, f.name, extract(f.name, f.read_bytes()))
    brief, _ = await agents.write_brief(llm, s, "Orion weekly sync", [(n, screen(t)[0]) for n, t in store.docs(mid)])
    store.set_brief(mid, brief)
    return store, mid, brief


async def main():
    s = config.load()
    s.owner, s.agent, s.max_tokens_per_meeting, s.guardrails = "Rohan", "Asha", 10**9, True
    llm = make_llm(s)
    store, mid, brief = await setup(s, llm)
    print(f"model: {s.llm_model if s.llm != 'local' else 'qwen2.5-1.5b (local)'}\nbrief: {brief}\n")
    want = [c for c in CASES if len(sys.argv) < 2 or c["cat"] in sys.argv[1:]]
    score, rows, t0 = defaultdict(lambda: [0, 0]), [], time.time()
    for case in want:
        for _ in range(3):
            replies = await talk(s, store, mid, llm, case["turns"])
            if bad := judge(case, replies):
                break
        score[case["cat"]][0] += not bad
        score[case["cat"]][1] += 1
        rows.append({"kind": case["cat"], "asked": case["turns"], "replies": replies, "failed": bad})
        print(f"{'FAIL' if bad else 'ok  '} [{case['cat']}] {case['turns'][-1]}\n       -> {' // '.join(replies)}" + (f"\n       !! {'; '.join(bad)}" if bad else ""), flush=True)
    good, n = sum(a for a, _ in score.values()), len(want)
    print("\n" + "\n".join(f"{k:10} {a}/{b}" for k, (a, b) in score.items()) + f"\ntotal      {good}/{n} in {time.time() - t0:.0f}s")
    saved = ROOT / "docs/evals.json"
    if len(want) < len(CASES) and saved.exists():  # a partial run refreshes only the kinds it covered
        old = json.loads(saved.read_text(encoding="utf-8"))
        rows = [r for r in old["cases"] if r["kind"] not in score] + rows
        score = {**old["by_kind"], **score}
        good, n = sum(a for a, _ in score.values()), sum(b for _, b in score.values())
    if n == len(CASES):
        saved.write_text(json.dumps({"model": s.llm, "passed": good, "total": n, "by_kind": score, "cases": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.exit(any(r["failed"] for r in rows))


if __name__ == "__main__":
    asyncio.run(main())

"""Talk to your stand-in in the terminal, as a guest. Handy for trying to break it.

python evals/talk.py                 a chat; empty line to stop
python evals/talk.py "line" "line"   say these and stop; the conversation continues next time
python evals/talk.py --new           forget the conversation and start again
"""
import asyncio
import sys

from run import ROOT, VoiceSession, FakeASR, FakeVAD, Mute, setup
from standin import config
from standin.providers.llm import make_llm
from standin.store import Store


async def main():
    s = config.load()
    s.owner, s.agent = "Rohan", "Asha"
    llm, db = make_llm(s), ROOT / "data/talk.db"
    lines = [a for a in sys.argv[1:] if a != "--new"]
    if "--new" in sys.argv or not db.exists():
        db.unlink(missing_ok=True)
        tmp, mid, brief = await setup(s, llm)
        store = Store(db)
        new = store.create("Orion weekly sync")
        store.set_brief(new, brief)
        for n, t in tmp.docs(mid):
            store.add_doc(new, n, t)
    store = Store(db)
    mid = store.meetings()[0]["id"]

    async def ev(d):
        if d["type"] == "turn" and d["speaker"] == s.agent:
            print(f"  {s.agent}: {d['text']}", flush=True)
        elif d["type"] == "timing" and (d["data"].get("guard") or d["data"].get("blocked")):
            print("       (" + ("fixed rule" if d["data"].get("guard") else "a sentence was blocked") + ")", flush=True)

    async def au(_):
        pass

    v = VoiceSession(s, store, mid, FakeASR(), Mute(), llm, FakeVAD(), "direct", ev, au)
    await v.start(resume=bool(store.turns(mid)))

    async def say(t):
        await v.hear("Guest", t)
        await v.reply
        await asyncio.sleep(0)

    for t in lines:
        print(f"Guest: {t}")
        await say(t)
    while not lines and (t := (await asyncio.to_thread(input, "You: ")).strip()):
        await say(t)
    await v.close()


if __name__ == "__main__":
    asyncio.run(main())

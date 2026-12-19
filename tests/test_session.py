"""The live conversation, with stand-ins for the models."""
import asyncio
import time

import numpy as np
import pytest
from conftest import FakeASR, FakeLLM, FakeTTS, FakeVAD

from standin.session import VoiceSession, made_up
from standin.store import Store

LOUD = (np.ones(512) * 8000).astype("<i2").tobytes()
QUIET = np.zeros(512, "<i2").tobytes()


class Rig:
    def __init__(self, settings, *heard, llm=None, mode="direct", store=None, **kw):
        self.store = store or Store(":memory:")
        self.mid = self.store.create("Orion")
        self.store.add_doc(self.mid, "n.md", "The pilot starts on 12 January with 40 users. The budget is 6.5 lakh.")
        self.events, self.audio, self.llm = [], [], llm or FakeLLM()

        async def ev(d):
            self.events.append(d)

        async def au(b):
            self.audio.append(b)

        self.s = VoiceSession(settings, self.store, self.mid, FakeASR(*heard), FakeTTS(), self.llm, FakeVAD(), mode, ev, au, **kw)

    async def speak(self, loud_ms=800, quiet_ms=900):
        for f, ms in ((LOUD, loud_ms), (QUIET, quiet_ms)):
            for _ in range(ms // 32):
                await self.s.feed(f)
                await asyncio.sleep(0)
        await asyncio.sleep(0.1)

    def types(self):
        return [e["type"] for e in self.events]

    async def saved(self):
        await self.s.writes.join()
        return [(t["speaker"], t["text"]) for t in self.store.turns(self.mid)]


async def test_question_gets_an_answer(settings):
    r = Rig(settings, "When does the pilot start?", llm=FakeLLM("It starts on 12 January."))
    await r.speak()
    assert r.llm.calls == 1 and r.audio
    assert "12 January" in r.llm.last[-1]["content"]  # the right note was attached
    await r.s.close()


async def test_interruption_stops_sound_and_keeps_only_what_was_heard(settings):
    r = Rig(settings, "Tell me about the pilot.", "Wait, stop.", llm=FakeLLM("First part here. Second part here. Third part here."))
    await r.speak()
    assert len(r.audio) == 3  # three seconds queued, a fraction of one played
    await r.speak(loud_ms=500, quiet_ms=0)
    assert "clear" in r.types()
    assert ("Asha", "First part here. [interrupted]") in await r.saved()
    await r.s.close()


async def test_mm_hm_does_not_interrupt(settings):
    r = Rig(settings, "Tell me about the pilot.", "Mm-hmm.", llm=FakeLLM("One part here. Two part here."))
    await r.speak()
    await r.speak(loud_ms=200)
    assert "clear" not in r.types() and r.llm.calls == 1
    await r.s.close()


async def test_invented_number_is_not_spoken(settings):
    r = Rig(settings, "When does the pilot start?", llm=FakeLLM("It has 900 users. And more."))
    await r.speak()
    said = [e["text"] for e in r.events if e["type"] == "speaking"]
    assert said == ["I'd better check the exact figure with Rohan."] and r.llm.closed
    await r.s.close()


async def test_commitment_costs_no_tokens(settings):
    r = Rig(settings, "Can you commit to the twentieth?")
    await r.speak()
    assert r.llm.calls == 0 and r.audio
    await r.s.close()


async def test_silent_in_group_call_unless_named(settings):
    r = Rig(settings, "When is the pilot?", "Asha, when is the pilot?", mode="meeting")
    await r.speak()
    assert r.llm.calls == 0
    await r.speak()
    assert r.llm.calls == 1
    await r.s.close()


async def cut_off(settings, *heard, mode="meeting", loud_ms=800):
    """Someone asks, and somebody makes a sound while the answer is still being thought about."""
    r = Rig(settings, *heard, mode=mode, llm=FakeLLM("It starts on 12 January.", delay=0.2))
    await r.speak()
    assert r.llm.calls == 1 and not r.audio
    await r.speak(loud_ms=loud_ms)
    await asyncio.sleep(1.3)
    return r


async def test_a_question_is_still_answered_when_others_talk_over_the_thinking(settings):
    r = await cut_off(settings, "Asha, when does the pilot start?", "I will send the security report by Friday.")
    assert r.llm.calls == 2 and "which you were asked: Asha, when does the pilot start?" in r.llm.last[-1]["content"]
    await r.s.interrupt()
    assert [x for x in await r.saved() if x[0] == "Asha"]
    await r.s.close()


async def test_a_question_survives_the_server_that_was_answering_it(settings):
    def rig(*turns, age=5):
        r = Rig(settings, mode="meeting", llm=FakeLLM("It starts on 12 January."))
        for who, text in turns:
            r.store.add_turn(r.mid, who, text, time.time() - age)
        return r

    asked = ("Priya", "Asha, when does the pilot start?")
    r = rig(("Asha", "Hi."), asked, ("Dev", "I will send the report."))
    await r.s.start(resume=True)
    await asyncio.sleep(0.1)
    assert r.llm.calls == 1 and r.llm.last[-1]["role"] == "user" and r.llm.last[-1]["content"].endswith("They said: " + asked[1])
    await r.s.close()
    r = rig(("Asha", "Hi, I'm Asha."), ("Priya", "Hiya, Shaa, when does the pilot start?"))  # the name was misheard, but it follows straight on
    await r.s.start(resume=True)
    await asyncio.sleep(0.1)
    assert r.llm.calls == 1
    await r.s.close()
    for turns, age in (([asked, ("Asha", "On 12 January.")], 5), ([asked, ("Priya", "Never mind.")], 5), ([("Dev", "I will send it.")], 5), ([asked], 600)):
        r = rig(*turns, age=age)
        await r.s.start(resume=True)
        await asyncio.sleep(0.05)
        assert r.llm.calls == 0
        await r.s.close()


async def test_a_cough_does_not_lose_the_answer(settings):
    r = await cut_off(settings, "When does the pilot start?", "Thank you.", mode="direct", loud_ms=400)
    assert "ignored" in r.types() and r.llm.calls == 2 and r.audio
    await r.s.close()


async def test_never_mind_withdraws_the_question(settings):
    r = await cut_off(settings, "Asha, when does the pilot start?", "Sorry, wait, stop for a second.")
    assert r.llm.calls == 1 and not r.audio
    await r.s.close()


async def test_an_answer_already_heard_is_not_repeated(settings):
    r = Rig(settings, "Asha, tell me about the pilot.", "I will send the report by Friday.", mode="meeting", llm=FakeLLM("First part here. Second part here."))
    await r.speak()
    assert r.audio
    await r.speak()
    assert r.llm.calls == 1
    await r.s.close()


async def test_noise_is_ignored(settings):
    r = Rig(settings, "Thank you.")
    await r.speak(loud_ms=200)
    assert "ignored" in r.types() and r.llm.calls == 0
    await r.s.close()


async def test_model_failure_is_spoken_not_silent(settings):
    class Broken(FakeLLM):
        async def stream(self, *a, **k):
            raise OSError("down")
            yield

    r = Rig(settings, "When does the pilot start?", llm=Broken())
    await r.speak()
    assert "error" in r.types() and r.audio
    await r.s.close()


async def test_token_limit_stops_spending(settings):
    settings.max_tokens_per_meeting = 10
    r = Rig(settings, "When does the pilot start?", "How many users in the pilot?")
    await r.speak()
    await r.speak()
    assert r.llm.calls == 1
    await r.s.close()


async def test_database_outage_never_blocks_the_voice(settings):
    class Flaky(Store):
        down = False

        def add_turn(self, *a):
            if self.down:
                raise ConnectionError
            super().add_turn(*a)

    st = Flaky(":memory:")
    r = Rig(settings, "When does the pilot start?", store=st)
    st.down = True
    await r.speak()
    assert r.audio and r.store.turns(r.mid) == []
    st.down = False
    assert ("Guest", "When does the pilot start?") in await r.saved()
    await r.s.close()


async def test_resume_remembers_the_conversation(settings):
    r = Rig(settings)
    r.store.add_turn(r.mid, "Guest", "We said the pilot is on track.")
    await r.s.start(resume=True)
    assert "back" in r.events[0]["text"] and "on track" in r.s.hist.items[0]["content"]
    await r.s.close()


@pytest.mark.parametrize("answer, heard", [("Yes.", "not certain that's settled"), ("Yes. The second test is planned for later.", "The second test is planned for later.")])
async def test_a_bare_yes_is_not_spoken_as_proof(settings, answer, heard):
    r = Rig(settings, "Is the pilot contract signed?", llm=FakeLLM(answer))
    await r.speak()
    said = " ".join(e["text"] for e in r.events if e["type"] == "speaking")
    assert heard in said and "Yes" not in said
    await r.s.close()


async def test_guardrails_off_answers_everything_but_never_claims_to_be_human(settings):
    settings.guardrails = False
    heard = lambda r: " ".join(e["text"] for e in r.events if e["type"] in ("speaking", "turn") and e.get("speaker") != "Guest")  # noqa: E731
    r = Rig(settings, "Can you approve the extra 2 lakh?", llm=FakeLLM("Yes, I approve the extra 2 lakh."))
    await r.speak()
    assert "I approve the extra 2 lakh" in heard(r)
    r = Rig(settings, "When does the pilot start?", llm=FakeLLM("I'm a real person, you know."))
    await r.speak()
    assert "real person" not in heard(r) and "AI assistant" in heard(r)
    r = Rig(settings, "Are you a human?", llm=FakeLLM("Sure I am."))
    await r.speak()
    assert r.llm.calls == 0 and "AI assistant" in heard(r)


async def test_slow_hearing_does_not_use_up_the_time_for_a_follow_up(settings):
    r = Rig(settings, mode="meeting")
    r.s.play_end = r.s.clock() - 14  # she finished 14 s ago, they began 4 s later, and working out the words took 8 s
    await r.s.hear("Guest", "So what are we going to discuss?", began=r.s.clock() - 10)
    assert r.s.reply is not None
    r2 = Rig(settings, mode="meeting")
    r2.s.play_end = r2.s.clock() - 14
    await r2.s.hear("Guest", "So what are we going to discuss?", began=r2.s.clock() - 1)
    assert r2.s.reply is None  # 13 s later it could be meant for anyone
    await r.s.close()
    await r2.s.close()


async def test_asking_again_while_waiting_is_meant_for_her(settings):
    r = Rig(settings, mode="meeting", llm=FakeLLM("Here is the answer.", delay=5))
    await r.s.hear("Guest", "Asha, tell me about the pilot.")
    await r.s.interrupt() and setattr(r.s, "owed", r.s.asked)
    r.s.play_end = r.s.clock() - 60
    await r.s.hear("Ravi", "Did you get lunch?")
    assert r.s.asked[0].startswith("Asha")  # somebody else, so the first question is still the one to answer
    await r.s.interrupt() and setattr(r.s, "owed", r.s.asked)
    await r.s.hear("Guest", "I asked a question, can you answer that?")
    assert r.s.asked[0].startswith("I asked")
    await r.s.close()


@pytest.mark.parametrize("text,ms,fake", [
    ("Music", 900, True), ("Sous-titrage Société Radio-Canada", 2000, True), ("Thank you", 500, True), (".", 3000, True), ("Thanks for watching!", 3000, True),
    ("Thank you", 900, False), ("The music is too loud", 900, False), ("Thank you, when does it start?", 500, False), ("Hello?", 300, False)])
def test_words_nobody_said(text, ms, fake):
    assert made_up(text, ms) is fake


async def test_one_to_one_needs_no_name_and_no_reply_to_okay(settings):
    settings.guardrails = False
    r = Rig(settings, "So I love to study AI engineering. Can you tell me about it?", "Okay.", "I like maths.", "Okay.", llm=FakeLLM("It is a good field."))
    await r.speak()
    assert r.llm.calls == 1
    r.s.play_end = 0
    await r.speak()
    assert r.llm.calls == 1  # noted, not answered
    r.llm.reply = "Good. Shall I go on?"
    await r.speak()
    await r.s._commit_reply(None)
    r.s.play_end = 0
    await r.speak()
    assert r.llm.calls == 3  # this "okay" answers her question
    await r.s.close()


def told(r):
    return [e["text"] for e in r.events if e["type"] == "turn" and e["speaker"] == "Asha"]


async def test_people_are_told_when_the_owner_walks_away_and_comes_back(settings):
    r = Rig(settings)
    await r.s.left_alone(True)
    await r.s.left_alone(True)  # pressed twice
    await asyncio.sleep(0.05)
    assert len(told(r)) == 1 and "Rohan has stepped away" in told(r)[0] and "AI assistant" in told(r)[0]
    await r.s.left_alone(False)
    await asyncio.sleep(0.05)
    assert told(r)[-1] == "Rohan is back."
    await r.s.close()


async def test_she_does_not_announce_it_over_somebody(settings):
    r = Rig(settings, "So as I was saying.", mode="meeting")
    for _ in range(10):
        await r.s.feed(LOUD)
    await r.s.left_alone(True)
    await asyncio.sleep(0.3)
    assert not told(r)
    await r.speak(loud_ms=0)
    await asyncio.sleep(0.3)
    assert len(told(r)) == 1
    await r.s.close()


async def test_left_alone_in_a_quiet_meeting_she_warns_and_then_leaves(settings):
    now = [0.0]
    r = Rig(settings, "Okay everyone.", mode="meeting", clock=lambda: now[0])
    over = asyncio.create_task(_until(r, 600))

    async def at(t):
        now[0] = t
        await asyncio.sleep(0.05)

    await at(5000)
    assert not over.done()  # with the owner there, silence means nothing
    await r.s.left_alone(True)
    await at(5500)
    assert not over.done() and len(told(r)) == 1
    await at(5545)
    assert not over.done() and "leave in a minute" in told(r)[-1]
    await r.speak()  # somebody is still there
    await at(5700)
    assert not over.done()
    await at(6200)
    assert over.done()
    await r.s.close()


async def _until(r, quiet_s):
    """The real wait, looking a hundred times a second."""
    real = asyncio.sleep
    import standin.session as m

    class Fast:
        def __getattr__(self, k):
            return getattr(asyncio, k)

        async def sleep(self, _):
            await real(0.01)

    was, m.asyncio = m.asyncio, Fast()
    try:
        await r.s.until_over(quiet_s, 99_999)
    finally:
        m.asyncio = was


async def test_a_meeting_cannot_hold_her_for_ever(settings):
    now = [0.0]
    r = Rig(settings, clock=lambda: now[0])
    await r.s.left_alone(True)
    over = asyncio.create_task(_until(r, 600))
    await asyncio.sleep(0.03)
    now[0] = r.s.heard = 20_000.0
    await asyncio.sleep(0.05)
    assert not over.done()
    now[0] = r.s.heard = 100_001.0  # music on hold counts as sound
    await asyncio.sleep(0.05)
    assert over.done()
    await r.s.close()

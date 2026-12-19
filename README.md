# Standin

An AI assistant that attends a meeting for you: it reads your documents and emails, talks, and drafts minutes for you to approve. It always says it is an AI and never agrees to anything on your behalf.

Open `docs/index.html` for the full story: every phase, diagram, break, fix, trade-off and cost.
Open `docs/interview.html` for every problem and fix, and how to explain each one. Add new ones to `docs/problems.json`, then run `python docs/build.py`.

## Run

    .\start.ps1      one server, free, everything on this computer
    .\cluster.ps1    two servers, load balancer, Postgres, Redis, Floci, monitoring (needs Docker Desktop)
    .\cluster.ps1 -Meet   the same, plus the bot that joins Google Meet (first build is large and slow)

Set your name in `.env` (`STANDIN_OWNER`). Add a free `GROQ_API_KEY` there for much faster replies. `STANDIN_GUARDRAILS=off` turns the answer checks off for testing; turn it back on before a real meeting. Needs Windows and Python 3.12. The first run downloads about 2 GB.

## Continue on another laptop

1. Copy this whole folder. `models/` may be left out.
2. Run `.\start.ps1`.
3. To keep cluster data, run `.\backup.ps1` before copying and `.\backup.ps1 -Restore <name>` after.

`.env` holds passwords and keys. Move it privately and never commit it.

## Where things are

| | |
|---|---|
| `standin/session.py` | the live conversation: turns, interruptions, speaking |
| `standin/agents.py` | the agents and the rules they cannot break |
| `standin/knowledge.py` | reading documents, removing private and hostile passages |
| `standin/providers/` | hearing, voice and language models, local and cloud |
| `standin/providers/router.py` | which provider to use, and what happens when one runs out |
| `standin/web/stage.*`, `standin/web/call.js` | attending through a tab you share |
| `standin/meet.py`, `deploy/meet/` | attending as a guest bot in Google Meet |
| `standin/shared.py`, `store.py` | leases, cache, limits, encrypted files, database |
| `evals/` | attacks, chat, transcription test |
| `tests/` | automated tests |

## Next

Phase 4: put `ELEVENLABS_API_KEY` and `SARVAM_API_KEY` in `.env`, run `python evals/hearing.py`, compare, then set the order, for example `STANDIN_ASR=eleven,sarvam,local`.
Phase 5: try a real meeting with the shared tab: choose Open the meeting tab and follow the steps on it. If you have to go, choose Carry on without me there: she leaves after 10 quiet minutes (`STANDIN_AWAY_MINUTES`) and drafts the minutes. Then try the Google Meet bot, which Google will probably refuse. `python scripts/check_tab.py --break` and `python scripts/check_meeting.py --kill` test both without a meeting.

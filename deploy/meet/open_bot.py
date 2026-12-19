"""Turns Attendee into a bot that does not hide what it is, and fits it to Standin.

Attendee normally disguises itself from Google Meet: it erases Chrome's automation marker, replays recorded human
mouse movements, and keeps rejoining after Google refuses. Asha says she is an AI, so her browser does not pretend
otherwise. If Google refuses an automated guest, that is the answer, and Standin reports it.

Every edit must match exactly once. If a newer Attendee changes one of these lines, this stops instead of quietly
building a bot that hides again.
"""
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])


def edit(name: str, *changes: tuple[str, str]) -> None:
    f = root / name
    text = f.read_text(encoding="utf-8")
    for old, new in changes:
        if text.count(old) != 1:
            sys.exit(f"{name}: expected one match, found {text.count(old)}, for:\n{old[:200]}")
        text = text.replace(old, new)
    f.write_text(text, encoding="utf-8", newline="\n")


# 1. Leave ChromeDriver's automation marker in place.
docker = root / "Dockerfile"
text = docker.read_text(encoding="utf-8")
text, n = re.subn(r"COPY bots/web_bot_adapter/patch_chromedriver\.py .*?&& rm /tmp/patch_chromedriver\.py\n", "", text, flags=re.S)
if n != 1 or "patch_chromedriver" in text:
    sys.exit("Dockerfile: the ChromeDriver patch step was not where it was expected")
docker.write_text(text, encoding="utf-8", newline="\n")

# 2. Leave navigator.webdriver and Chrome's own automation flag switched on.
edit("bots/web_bot_adapter/web_bot_adapter.py",
     ('        options.add_argument("--disable-blink-features=AutomationControlled")\n', ""),
     ('        options.add_experimental_option("excludeSwitches", ["enable-automation"])\n', ""))

# 3. Plain clicks and typing by default, and a refusal is final.
edit("bots/models.py", ('.get("ui_interaction_mode", "humanized")', '.get("ui_interaction_mode", "robotic")'))
edit("bots/google_meet_bot_adapter/google_meet_ui_methods.py",
     ('                    logger.warning("Google is blocking us at the name input step and the bot is not signed in. Reloading the meeting URL.")\n'
      "                    self.driver.get(self.meeting_url)\n                    continue\n",
      '                    self.look_for_blocked_element("name_input")\n'),
     ('            raise UiGoogleBlockingUsException("You can\'t join this video call", step)',
      "            from bots.web_bot_adapter.ui_methods import UiBlockedByCaptchaException  # reported once, never retried\n\n"
      '            raise UiBlockedByCaptchaException("Google Meet refused an automated guest", step)'))

# 4. A meeting may last longer than the one hour after which the task would be stopped.
edit("bots/tasks/run_bot_task.py", ("soft_time_limit=3600", "soft_time_limit=4 * 3600"))

(root / "MODIFIED.md").write_text(
    "# This copy of Attendee has been modified\n\nOriginal: https://github.com/attendee-labs/attendee, Elastic License 2.0, see LICENSE.\n\n"
    "Changed by Standin's deploy/meet/open_bot.py: the parts that hide automation from Google Meet are removed, a refusal "
    "is not retried, and one task may run for four hours.\n", encoding="utf-8")
print("Attendee prepared: no disguise")

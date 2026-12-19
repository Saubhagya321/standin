"""Refreshes both pages: index.html (the phases) and interview.html (every problem and its fix).
Run after evals/run.py or evals/hearing.py, or after adding to problems.json."""
import datetime
import json
import re
from html import escape
from pathlib import Path

here = Path(__file__).resolve().parent
today = f"{datetime.date.today():%d %B %Y}"
data = {"date": today, **{k: json.loads((here / f"{k}.json").read_text(encoding="utf-8")) for k in ("evals", "hearing")}}
page = (here / "template.html").read_text(encoding="utf-8")
blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")  # results contain text from tests; keep it from closing the script
(here / "index.html").write_text(page.replace("/*DATA*/null", blob), encoding="utf-8")

topics = json.loads((here / "problems.json").read_text(encoding="utf-8"))
slug = lambda t: re.sub(r"\W+", "-", t.lower()).strip("-")  # noqa: E731
nav, body = [], []
for t in topics:
    nav.append(f'<a href="#{slug(t["topic"])}">{escape(t["topic"])}<small>{len(t["items"])} to know</small></a>')
    body.append(f'<section id="{slug(t["topic"])}"><h2>{escape(t["topic"])}</h2><p>{escape(t["intro"])}</p>')
    for p in t["items"]:
        e = {k: escape(str(v)) for k, v in p.items()}
        body.append(f'<article><h3>{e["title"]}</h3><dl><dt>Why</dt><dd>{e["why"]}</dd><dt>Fix</dt><dd>{e["fix"]}</dd><dt>Trade-off</dt><dd>{e["cost"]}</dd></dl>'
                    f'<p class="say">{e["say"]}</p><p class="where">Phase {e["phase"]}. Read <code>{e["code"]}</code></p></article>')
    body.append("</section>")
style = re.search(r"<style>(.*?)</style>", page, re.S)[1]
out = (here / "interview.template.html").read_text(encoding="utf-8")
for k, v in {"STYLE": style, "NAV": "\n".join(nav), "BODY": "\n".join(body), "DATE": today, "COUNT": str(sum(len(t["items"]) for t in topics)),
             "PASSED": str(data["evals"]["passed"]), "TOTAL": str(data["evals"]["total"])}.items():
    out = out.replace("{{" + k + "}}", v)
(here / "interview.html").write_text(out, encoding="utf-8")
print("docs/index.html and docs/interview.html refreshed")

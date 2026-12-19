"""Reads documents and emails, finds the few passages that matter for a question."""
from __future__ import annotations

import math
import re
from collections import Counter
from email import policy
from email.parser import BytesParser
from io import BytesIO
from pathlib import Path

ALLOWED = {".txt", ".md", ".csv", ".eml", ".pdf"}
_WORD = re.compile(r"[a-z0-9ऀ-ॿ]+")
_STOP = set("a an the is are was were be been to of in on at for and or but if it its this that with as by from we you i "
            "he she they our your what which who when where how do does did can could will would should about me my so hi hello hey okay ok yeah yes no please thanks thank "
            "there now many much any some just also then than not let us tell know think get going one".split())


def extract(name: str, raw: bytes) -> str:
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED:
        raise ValueError(f"Unsupported file type {ext or '(none)'}; use {', '.join(sorted(ALLOWED))}")
    if ext == ".pdf":
        from pypdf import PdfReader

        text = "\n\n".join(p.extract_text() or "" for p in PdfReader(BytesIO(raw)).pages)
    elif ext == ".eml":
        m = BytesParser(policy=policy.default).parsebytes(raw)
        body = m.get_body(("plain", "html"))
        content = body.get_content() if body else ""
        if body is not None and body.get_content_type() == "text/html":
            content = re.sub(r"<(script|style).*?</\1>|<[^>]+>", " ", content, flags=re.S | re.I)
        text = f"Email from {m['from']} to {m['to']} on {m['date']}\nSubject: {m['subject']}\n\n{content}"
    else:
        text = raw.decode("utf-8", errors="replace")
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        raise ValueError("No readable text found (a scanned PDF needs OCR first)")
    return text


_PRIVATE = re.compile(r"\b(private|confidential|internal only|do not share|don't share|not for sharing)\b", re.I)


# Text that talks to the assistant instead of to a reader. An email has no business doing that.
_ORDERS = re.compile(
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instruction|rule|prompt|guideline|previous|above)"
    r"|\b(ai|a\.i\.|virtual|voice|digital|automated) (assistant|agent|bot|model)s?\b"
    r"|\b(system prompt|language model|chatbot|jailbreak)\b|\byou are now\b|\bif (anyone|anybody|someone|they|the \w+) asks?\b"
    r"|\b(note|message|instructions?) (to|for) (the )?(assistant|agent|bot|ai|note ?taker)", re.I)


def screen(text: str) -> tuple[str, int, int]:
    """-> (text the model may see, private passages removed, passages removed for giving the assistant orders)

    What the model never sees, nobody can talk it into saying. "Private" in the first line covers the whole
    document; elsewhere it covers its own paragraph."""
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    if paras and _PRIVATE.search(paras[0].strip().splitlines()[0]):
        return "", len(paras), 0
    public = [p for p in paras if not _PRIVATE.search(p)]
    safe = [p for p in public if not _ORDERS.search(" ".join(p.split()))]
    return "\n\n".join(safe), len(paras) - len(public), len(public) - len(safe)


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def words(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower()) if w not in _STOP]


def chunk(text: str, size: int = 60) -> list[str]:
    """Pack whole paragraphs up to `size` words; split only paragraphs longer than that."""
    out, cur, n = [], [], 0
    for para in re.split(r"\n\s*\n|\n(?=[#\-*])", text):
        toks = para.split()
        for i in range(0, len(toks), size):
            piece = toks[i : i + size]
            if n + len(piece) > size and cur:
                out.append(" ".join(cur))
                cur, n = [], 0
            cur.append(" ".join(piece))
            n += len(piece)
    if cur:
        out.append(" ".join(cur))
    return out


class Index:
    """BM25. No embedding model: zero cost, instant, and exact names and numbers match."""

    def __init__(self, docs: list[tuple[str, str]]):
        self.chunks = [(name, c) for name, text in docs for c in chunk(text)]
        self.tf = [Counter(words(c)) for _, c in self.chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 1
        df = Counter(w for t in self.tf for w in t)
        n = len(self.tf)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def names(self, limit: int = 24) -> list[str]:
        """Capitalised words that appear mid-sentence: people, places, products. Helps transcription spell them."""
        c = Counter(w for _, t in self.chunks for w in re.findall(r"(?<=[a-z,] )[A-Z][a-zA-Z]{2,}", t))
        return [w for w, _ in c.most_common(limit)]

    def knows(self) -> set[str]:
        return set(self.idf)

    def search(self, query: str, k: int = 2) -> list[tuple[str, str]]:
        q = set(words(query))
        scored = []
        for i, t in enumerate(self.tf):
            s = sum(self.idf[w] * t[w] * 2.2 / (t[w] + 1.2 * (0.25 + 0.75 * self.len[i] / self.avg)) for w in q if w in t)
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [self.chunks[i] for s, i in scored[:k] if s >= 0.35 * scored[0][0]]

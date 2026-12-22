#!/usr/bin/env python3
"""Fetch the texts whose tokens rank the tail of the draft panel, and write them as plain text.

    python3 crates/moe-engine/scripts/draft_words_sources.py OUT_DIR

The result is one file per group (`<language>-<kind>.txt`, parts separated by an empty line) and
`sources.json` with the address, licence and SHA-256 of everything that was read. Only token
counts of these texts go into the repository (`examples/draft_words.rs`), no text. Sources:

- `chat`: OpenAssistant OASST2 (Apache-2.0), messages in German and English that passed review,
  from a fixed revision. No user ids are kept.
- `eu`: legislation and communications of the European Union in both languages, the same
  documents in each. (c) European Union, reused under Commission Decision 2011/833/EU,
  CC BY 4.0; changes: markup removed.
- `own`: the evaluation corpus of this repository (CC0-1.0), without the files whose
  continuations are used to check the panel (`HELD_OUT`).
"""

import gzip
import hashlib
import html
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

OASST = (
    "https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/"
    "179dd21fc55192153d94adb0e0ce8f69e222bf75/2023-11-05_oasst2_ready.messages.jsonl.gz"
)
CELLAR = "http://publications.europa.eu/resource/celex/"
# Law on everyday matters and communications of the Commission, chosen by subject.
CELEX = """
32016R0679 32022R2065 32024R1689 32011L0083 32011R1169 32009L0048 32023R0988 32015L2302
32023R1230 32019L0770 32023R1542 32018L2001
52019DC0640 52020DC0380 52020DC0381 52021DC0102 52020DC0067 52018DC0237 52021DC0118
52020DC0098 52020DC0662 52020DC0152 52021DC0101 52020DC0274
""".split()
HELD_OUT = ("prose-de/01-", "prose-en/01-", "technical/01-", "code/01-")
CORPUS = Path(__file__).resolve().parents[3] / "eval" / "corpus"


def fetch(url, **headers):
    request = urllib.request.Request(url, headers={"User-Agent": "moe-draft-words/1", **headers})
    try:
        with urllib.request.urlopen(request, timeout=120) as reply:
            return reply.read()
    except urllib.error.HTTPError as error:
        # A document with annexes: the reply lists its parts, the text itself first.
        parts = re.findall(r'href="([^"]+)"', error.read().decode()) if error.code == 300 else []
        if not parts:
            raise
        return fetch(sorted(parts)[0], **headers)


def plain(page):
    text = re.sub(r"(?is)<(script|style|head)\b.*?</\1>", " ", page)
    text = re.sub(r"(?i)</(p|div|tr|td|h[1-6]|li|table)>|<br\s*/?>", "\n", text)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text)).replace("\xa0", " ")
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    texts = {f"{lang}-{kind}": [] for kind in ("chat", "eu", "own") for lang in ("de", "en")}
    sources = []

    raw = fetch(OASST)
    sources.append({"group": "chat", "url": OASST, "licence": "Apache-2.0",
                    "sha256": hashlib.sha256(raw).hexdigest()})
    for line in gzip.decompress(raw).decode().splitlines():
        message = json.loads(line)
        if message["lang"] in ("de", "en") and not message["deleted"]:
            texts[f"{message['lang']}-chat"].append(message["text"])

    for celex in CELEX:
        for lang, code in (("de", "deu"), ("en", "eng")):
            headers = {"Accept": "application/xhtml+xml", "Accept-Language": code}
            try:
                raw = fetch(CELLAR + celex, **headers)
            except OSError as error:
                print(f"left out: {celex} {lang}: {error}", file=sys.stderr)
                continue
            text = plain(raw.decode("utf-8", "replace"))
            texts[f"{lang}-eu"].append(text)
            sources.append({"group": "eu", "url": CELLAR + celex, "language": lang,
                            "licence": "CC-BY-4.0", "attribution": "(c) European Union",
                            "sha256_text": hashlib.sha256(text.encode()).hexdigest()})

    for item in sorted(CORPUS.glob("*/*")):
        name = item.relative_to(CORPUS).as_posix()
        if name.startswith(HELD_OUT) or name.startswith(("code/", "structured/")):
            continue
        text = item.read_text(encoding="utf-8")
        if name.endswith(".chat.json"):
            text = "\n".join(m["content"] for m in json.loads(text)["messages"])
        german = len(re.findall(r"\b(der|die|das|und|nicht|ist)\b", text))
        english = len(re.findall(r"\b(the|and|not|is|of|to)\b", text))
        texts["de-own" if german > english else "en-own"].append(text)
        sources.append({"group": "own", "path": f"eval/corpus/{name}", "licence": "CC0-1.0",
                        "sha256": hashlib.sha256(item.read_bytes()).hexdigest()})

    for name, parts in texts.items():
        (out / f"{name}.txt").write_text("\n\n".join(parts), encoding="utf-8")
        print(name, len(parts), "texts", sum(map(len, parts)), "characters")
    (out / "sources.json").write_text(json.dumps(sources, indent=1) + "\n")


if __name__ == "__main__":
    main()

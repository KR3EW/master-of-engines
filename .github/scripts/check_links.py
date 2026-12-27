#!/usr/bin/env python3
"""Checks the links in every Markdown file and issue form of this repository.

    python3 .github/scripts/check_links.py            files, images and headings; needs no network
    python3 .github/scripts/check_links.py --online   also asks every web address once

Links to this repository on GitHub (blob/main, tree/main, issue forms) count as links to files. Needs
Python 3.9 or newer and nothing else. Exit status: 0 all good, 1 something is broken.
"""

import argparse
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

OWN = "https://github.com/KR3EW/master-of-engines/"
FENCE = re.compile(r"^\s*(```|~~~)")
# [text](target) and ![alt](target), also with a title; the target has no spaces.
INLINE = re.compile(r"\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
HTML = re.compile(r"(?:href|src|srcset)=\"([^\"\s]+)\"")
REFERENCE = re.compile(r"^\s{0,3}\[[^\]]+\]:\s+<?(\S+?)>?(?:\s|$)")
BARE = re.compile(r"https://[^\s)>\"'`|]+")


def tracked(root):
    """Files Git knows or would add."""
    listed = subprocess.run(
        ["git", "-C", root, "ls-files", "--cached", "--others", "--exclude-standard"],
        check=True, capture_output=True, text=True,
    )
    return sorted(set(listed.stdout.splitlines()))


def lines_without_code(text):
    """Number and text of every line outside of fenced code; code spans are blanked."""
    inside = False
    for number, line in enumerate(text.splitlines(), 1):
        if FENCE.match(line):
            inside = not inside
        elif not inside:
            yield number, re.sub(r"`[^`]*`", lambda m: " " * len(m.group()), line), line


def anchors(text):
    """The names GitHub gives to the headings of a Markdown text."""
    found, seen = set(), {}
    for _, _, line in lines_without_code(text):
        match = re.match(r"#{1,6}\s+(.*?)\s*#*$", line)
        if match:
            title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", match.group(1))
            name = re.sub(r"[^\w\- ]", "", title.lower()).strip().replace(" ", "-")
            count = seen.get(name, 0)
            seen[name] = count + 1
            found.add(name if count == 0 else "%s-%d" % (name, count))
        found.update(re.findall(r"<a (?:name|id)=\"([^\"]+)\"", line))
    return found


def targets(name, text):
    """Line number and target of every link of a file."""
    if not name.endswith(".md"):
        for number, line in enumerate(text.splitlines(), 1):
            for address in BARE.findall(line):
                yield number, address.rstrip(".,")
        return
    for number, plain, _ in lines_without_code(text):
        links = INLINE.findall(plain) + HTML.findall(plain) + REFERENCE.findall(plain)
        yield from ((number, link) for link in links)


def own_path(address):
    """The path in this repository a web address stands for, or None if it is not one of main."""
    rest = address[len(OWN):]
    match = re.match(r"(?:blob|tree)/main/(.+)", rest)
    if match:
        return match.group(1)
    match = re.match(r"issues/new\?template=([\w.-]+)$", rest)
    return ".github/ISSUE_TEMPLATE/" + match.group(1) if match else None


def ask(address):
    """What is wrong with a web address, or None."""
    request = urllib.request.Request(address, headers={"User-Agent": "Mozilla/5.0 (link check)"})
    try:
        with urllib.request.urlopen(request, timeout=30):
            return None
    except urllib.error.HTTPError as error:
        # Some sites refuse programs; that says nothing about the page.
        return None if error.code in (403, 429) else "HTTP %d" % error.code
    except (OSError, ValueError) as error:
        return type(error).__name__


def main():
    parser = argparse.ArgumentParser(description="Checks the links of the documents.")
    parser.add_argument("--online", action="store_true", help="also ask every web address once")
    online = parser.parse_args().online
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    files = tracked(root)
    known = set(files) | {os.path.dirname(name) for name in files}
    for name in list(known):
        while name:
            name = os.path.dirname(name)
            known.add(name)
    texts = {}
    for name in files:
        if name.endswith(".md") or name.startswith(".github/ISSUE_TEMPLATE/"):
            with open(os.path.join(root, name), encoding="utf-8") as handle:
                texts[name] = handle.read()
    names = {name: anchors(text) for name, text in texts.items() if name.endswith(".md")}
    broken, web, count = [], {}, 0
    for name, text in texts.items():
        if name.startswith("eval/"):
            continue  # texts to compute with, not documents
        for number, link in targets(name, text):
            count += 1
            place = "%s:%d" % (name, number)
            address, _, anchor = link.partition("#")
            if address.startswith(("http://127.0.0.1", "mailto:")):
                continue
            if address.startswith(("http://", "https://")):
                path = own_path(address) if address.startswith(OWN) else None
                if path is None:
                    web.setdefault(address, []).append(place)
                    continue
            elif address:
                path = os.path.normpath(os.path.join(os.path.dirname(name), urllib.parse.unquote(address)))
            else:
                path = name
            path = path.rstrip("/")
            if path not in known and path != ".":
                broken.append("%s: no such file: %s" % (place, link))
            elif anchor and path in names and anchor not in names[path]:
                broken.append("%s: no such heading: %s" % (place, link))
    if online:
        for address, places in sorted(web.items()):
            wrong = ask(address)
            if wrong:
                broken.append("%s: %s: %s" % (", ".join(places[:3]), wrong, address))
    print("\n".join(broken))
    asked = "asked" if online else "not asked, see --online"
    print("%d links in %d files, %d web addresses (%s), %d broken" % (count, len(texts), len(web), asked, len(broken)))
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())

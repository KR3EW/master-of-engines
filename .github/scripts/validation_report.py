#!/usr/bin/env python3
"""Judge what the Khronos validation layer said during a run of the tests.

Usage: validation_report.py [--known FILE] [--expect REGEX] LOG
       validation_report.py --self-test

LOG has one JSON object per line, written by crates/moe-vk/src/validation.rs. Every message has
a subject:

  SYNC-HAZARD-<kind>: <earlier kernel or command> -> <later kernel or command>
  <id of the message>: <kernel>                       (or `-` if it is about no kernel)

A message passes only if an entry of FILE (.github/validation-known.json next to this directory
by default) describes it. An entry has an `id` and a `reason`, and besides:

  for a hazard      `previous`, `kernel` (`=`: the same as before) and the `binding` of the
                    buffer in the later kernel (`-` for a fill or a copy)
  for a test        `test`: every message with this id from a test that makes mistakes on purpose
  for anything else `message`

All but the reason and `=` are regular expressions that have to match the whole text. Everything
else fails the run: other messages, warnings included, a line that cannot be read, and a log
without a device, because then the layer was not there.

--expect turns the verdict around, for the canaries: the run passes only if at least one message
is not known and the subject of each such message matches REGEX.

Standard library only.
"""
import argparse
import collections
import json
import pathlib
import re
import sys

LAYER = "1.4.370"
KNOWN = pathlib.Path(__file__).resolve().parent.parent / "validation-known.json"
HAZARD = "SYNC-HAZARD-"
SHOWN = 40


def load_known(text):
    """The entries, compiled. An entry that would excuse too much is an error."""
    out = []
    for i, e in enumerate(json.loads(text)["known"]):
        if "test" in e:
            fields = {"id", "test"}
        elif str(e.get("id", "")).startswith(HAZARD):
            fields = {"id", "previous", "kernel", "binding"}
        else:
            fields = {"id", "message"}
        if set(e) != fields | {"reason"} or not all(isinstance(v, str) and v for v in e.values()):
            raise ValueError(f"entry {i}: needs exactly {sorted(fields)} and a reason")
        rules = {f: re.compile(e[f], re.S) for f in fields}
        for f, rule in rules.items():
            if rule.fullmatch("no-such-thing/at-all") or rule.fullmatch(""):
                raise ValueError(f"entry {i}: `{f}` matches everything")
        out.append((rules, e))
    return out


def properties(message):
    """The key-value section at the end of a message about a hazard."""
    section = message.partition("[Extra properties]\n")[2]
    pairs = (line.partition(" = ") for line in section.splitlines())
    return {k: v for k, eq, v in pairs if eq}


def kernel_of(m):
    for o in m["objects"]:
        if o["type"] == "PIPELINE" and o["name"]:
            return o["name"]
    named = re.search(r"VkPipeline 0x[0-9a-f]+\[([^\]]+)\]", m["message"])
    return named.group(1) if named else ""


def describe(m):
    """(earlier, later, subject) of a message."""
    if not m["id"].startswith(HAZARD):
        kernel = kernel_of(m)
        return "", kernel, f"{m['id']}: {kernel or '-'}"
    p = properties(m["message"])
    earlier = p.get("prior_debug_region") or p.get("prior_command") or "?"
    later = p.get("debug_region") or kernel_of(m) or p.get("command") or "?"
    return earlier, later, f"{m['id']}: {earlier} -> {later}"


def entry_for(m, known):
    earlier, later, _ = describe(m)
    seen = {
        "id": m["id"],
        "previous": earlier,
        "kernel": later,
        "binding": properties(m["message"]).get("descriptor_binding", "-"),
        "message": m["message"],
        "test": m["test"],
    }
    for rules, e in known:
        if e.get("kernel") == "=" and earlier != later:
            continue
        if all(r.fullmatch(seen[f]) for f, r in rules.items() if e[f] != "="):
            return e
    return None


def judge(lines, known, expect=None):
    """(whether the run passes, the report as lines)."""
    out, faults, excused = [], [], collections.Counter()
    unknown = collections.OrderedDict()
    layers = set()
    for n, line in enumerate(lines, 1):
        try:
            m = json.loads(line)
            if m["event"] == "instance":
                layers.add(m["layer"])
                continue
            entry = entry_for(m, known)
            subject = describe(m)[2]
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            faults.append(f"line {n} of the log cannot be read: {e!r}")
            continue
        if entry:
            excused[id(entry)] += 1
        else:
            unknown.setdefault(subject, []).append(m)
    if not layers:
        faults.append("no device was opened with the validation layer: nothing was checked")
    elif layers != {LAYER}:
        faults.append(f"validation layer {sorted(layers)} instead of {LAYER}")

    out.append(f"validation layer: {', '.join(sorted(layers)) or 'none'}")
    for _, e in known:
        if excused[id(e)]:
            pair = f"{e['previous']} -> {e['kernel']}" if "previous" in e else ""
            what = pair or e.get("message") or f"test {e['test']}"
            out.append(f"known, {excused[id(e)]} x {e['id']}: {what}")
            out.append(f"    {e['reason']}")
    for i, (subject, ms) in enumerate(unknown.items()):
        m = ms[0]
        out.append(f"NOT KNOWN, {len(ms)} x {subject}")
        if i < SHOWN:
            out.append(f"    first in {m.get('program')}, test {m.get('test')}, {m.get('severity')}")
            out += [f"    | {text}" for text in m["message"].splitlines()]
    out += [f"FAULT: {f}" for f in faults]

    if expect is None:
        ok = not unknown and not faults
        verdict = "nothing but known messages" if ok else (
            f"{len(unknown)} kind(s) of messages that are not known, {len(faults)} fault(s)"
        )
    else:
        others = [s for s in unknown if not re.fullmatch(expect, s)]
        ok = bool(unknown) and not others and not faults
        verdict = "refused for the expected reason" if ok else f"expected only: {expect}"
    out.append(f"validation {'passed' if ok else 'FAILED'}: {verdict}")
    return ok, out


def self_test():
    instance = json.dumps({"event": "instance", "layer": LAYER, "program": "t"})

    def message(id_, text, kernel="", severity="error", test="t"):
        objects = [{"type": "COMMAND_BUFFER", "name": ""}, {"type": "PIPELINE", "name": kernel}]
        return json.dumps(
            {"event": "message", "severity": severity, "id": id_, "message": text,
             "objects": objects, "program": "t", "test": test}
        )

    def hazard(kind, earlier, later, command="vkCmdDispatch", binding=3, test="t"):
        region = f"prior_debug_region = {earlier}\n" if "/" in earlier else ""
        prior = "vkCmdDispatch" if "/" in earlier else earlier
        text = (
            f"vkCmdDispatch(): {kind} hazard detected.\n[Extra properties]\n"
            f"message_type = BufferDescriptorError\ncommand = {command}\n"
            f"prior_command = {prior}\n{region}"
            + (f"descriptor_binding = {binding}\n" if later else "") + "seq_no = 3"
        )
        return message(HAZARD + kind, text, later, test=test)

    waw = HAZARD + "WRITE-AFTER-WRITE"
    known = load_known(json.dumps({"known": [
        {"id": waw, "previous": "a/.*", "kernel": "b/.*", "binding": "3", "reason": "r"},
        {"id": waw, "previous": "a/.*", "kernel": "vkCmdFillBuffer", "binding": "-",
         "reason": "r"},
        {"id": waw, "previous": "c/.*", "kernel": "=", "binding": "3", "reason": "r"},
        {"id": HAZARD + ".*", "test": "on_purpose", "reason": "r"},
        {"id": "VUID-x", "message": "only this.*", "reason": "r"},
    ]}))
    good = [
        ("nothing said", [instance]),
        ("known pair", [instance, hazard("WRITE-AFTER-WRITE", "a/1", "b/2")]),
        ("known fill", [instance, hazard("WRITE-AFTER-WRITE", "a/1", "", "vkCmdFillBuffer")]),
        ("known pair of one kernel", [instance, hazard("WRITE-AFTER-WRITE", "c/1", "c/1")]),
        ("mistake of a test", [instance, hazard("READ-AFTER-WRITE", "x/1", "y/1", test="on_purpose")]),
        ("known message", [instance, message("VUID-x", "only this\nand more")]),
    ]
    bad = [
        ("no layer", []),
        ("another layer", [instance.replace(LAYER, "1.3.0")]),
        ("other kind", [instance, hazard("READ-AFTER-WRITE", "a/1", "b/2")]),
        ("other order", [instance, hazard("WRITE-AFTER-WRITE", "b/2", "a/1")]),
        ("other binding", [instance, hazard("WRITE-AFTER-WRITE", "a/1", "b/2", binding=5)]),
        ("not the same kernel", [instance, hazard("WRITE-AFTER-WRITE", "c/1", "c/2")]),
        ("mistake of another test", [instance, hazard("READ-AFTER-WRITE", "x/1", "y/1")]),
        ("other id in that test", [instance, message("VUID-z", "z", test="on_purpose")]),
        ("other kernel", [instance, hazard("WRITE-AFTER-WRITE", "a/1", "bb/2")]),
        ("other earlier command", [instance, hazard("WRITE-AFTER-WRITE", "vkCmdCopyBuffer", "b/2")]),
        ("other text", [instance, message("VUID-x", "not only this")]),
        ("other id", [instance, message("VUID-xy", "only this")]),
        ("warning", [instance, message("WARNING-y", "only this", severity="warning")]),
        ("one bad among known", [instance, hazard("WRITE-AFTER-WRITE", "a/1", "b/2"),
                                 message("VUID-z", "z")]),
        ("broken line", [instance, '{"event": "message", "id"']),
        ("line without fields", [instance, '{"event": "message"}']),
    ]
    for want, cases in ((True, good), (False, bad)):
        for name, lines in cases:
            assert judge(lines, known)[0] is want, name
    raw = hazard("READ-AFTER-WRITE", "a/1", "b/2")
    wanted = HAZARD + "READ-AFTER-WRITE: a/1 -> b/2"
    assert judge([instance, raw], known, wanted)[0]
    assert not judge([instance], known, wanted)[0], "a canary nobody noticed"
    assert not judge([raw], known, wanted)[0], "a canary without the layer"
    assert not judge([instance, raw, message("VUID-z", "z")], known, wanted)[0], "something else"
    assert not judge([instance, hazard("WRITE-AFTER-WRITE", "a/1", "b/2")], known, ".*")[0]
    pair = {"id": waw, "previous": "a", "kernel": "b", "binding": "3", "reason": "r"}
    load_known(json.dumps({"known": [pair]}))
    for entry in (
        {**pair, "previous": ".*"},
        {**pair, "kernel": ".*"},
        {**pair, "binding": ".*"},
        {**pair, "reason": ""},
        {k: v for k, v in pair.items() if k != "previous"},
        {k: v for k, v in pair.items() if k != "binding"},
        {"id": HAZARD + ".*", "test": ".*", "reason": "r"},
        {"id": "VUID-x", "message": ".*", "reason": "r"},
        {"id": ".*", "message": "x", "reason": "r"},
    ):
        try:
            load_known(json.dumps({"known": [entry]}))
        except ValueError:
            continue
        raise AssertionError(f"accepted: {entry}")
    entries = load_known(KNOWN.read_text(encoding="utf-8"))
    print(f"self-test passed; {len(entries)} known messages in {KNOWN.name}")


def main():
    parser = argparse.ArgumentParser(description="Judge a log of the validation layer.")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--known", type=pathlib.Path, default=KNOWN)
    parser.add_argument("--expect")
    parser.add_argument("log", type=pathlib.Path, nargs="?")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.log is None:
        parser.error("LOG is missing")
    known = load_known(args.known.read_text(encoding="utf-8"))
    text = args.log.read_text(encoding="utf-8") if args.log.exists() else ""
    ok, report = judge(text.splitlines(), known, args.expect)
    print("\n".join(report))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

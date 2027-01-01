#!/usr/bin/env python3
"""Validate MoE leaderboard result files.

Standard library only, on purpose: the check for pull requests installs nothing.

What is checked, in this order:

1. File level: size limit, regular file, UTF-8, strict JSON (no duplicate keys, no NaN).
2. Schema: leaderboard/schema/result-0.4.schema.json (current), result-0.3.schema.json or
   result-0.2.schema.json (older files stay readable), chosen by the file's schema_version, with a small built-in
   validator that supports exactly the JSON Schema keywords the schemas use and refuses any
   other. Files of the retired format 0.1 are refused with a message that says so; a new
   submission must use the current format.
3. Consistency: statistics match the raw runs, hashes match their inputs, the result
   identifier matches the content, the file sits where its content says it belongs,
   accuracy and determinism carry exactly the fields of their status and kind, the
   list of approximation switches is empty if and only if the tier is exact, and (from
   format 0.3) every mandatory scenario has an English series. From format 0.4: the parts
   of a token count add up, a cold reading scenario reused next to nothing, users that did
   not write at the same time are marked, and the stated conditions fit together.
4. Plausibility: values that are impossible or outside the rules.
5. Private data: no string anywhere may look like a private network address, a home
   directory, a local host name, a MAC address, a mail address or a URL, and no key may
   be named like a field for such data.
6. Submission rules (with --submission): state, age, submitter, challenge.

A result file is data. This program never executes, imports or evaluates anything from
it, and it never prints a value taken from a file: messages name the position and the
rule only.

Exit status: 0 = everything valid, 1 = at least one finding, 2 = usage or internal error.
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import stat
import statistics
import subprocess
import sys
from collections import namedtuple

SCHEMA_VERSION = "0.4"
# Formats this validator reads, newest first. Files of an older readable format stay valid
# in the tree; a new submission must use SCHEMA_VERSION.
READABLE_SCHEMA_VERSIONS = ("0.4", "0.3", "0.2")
# Readable formats that do not state the origin of the tokens and all conditions.
FORMATS_WITHOUT_CONDITIONS = ("0.3", "0.2")
# Older formats: the schema files stay in the repository, files in them are refused.
RETIRED_SCHEMA_VERSIONS = ("0.1",)
# The language of the series that is ranked and compared with other engines.
RANKED_LANGUAGE = "en"
SUPPORTED_SUITE_VERSIONS = ("0.3", "0.2", "0.1")
MAX_BYTES_DEFAULT = 256 * 1024
RESULTS_DIR = "leaderboard/results"
FORMAT_EPOCH = datetime.datetime(2026, 12, 1, tzinfo=datetime.timezone.utc)
SUBMISSION_MAX_AGE_DAYS = 30
CHALLENGE_MAX_AGE_DAYS = 14

Finding = namedtuple("Finding", ["code", "pointer", "message"])


class UsageError(Exception):
    """Wrong invocation or a broken environment (not a problem of a result file)."""


class SchemaError(Exception):
    """The schema itself uses something this validator does not implement."""


# --------------------------------------------------------------------------------------
# Strict JSON loading
# --------------------------------------------------------------------------------------


def _reject_duplicate_keys(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError("duplicate object key")
        seen[key] = value
    return seen


def _reject_constant(_name):
    raise ValueError("NaN and Infinity are not allowed")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("number is out of range")
    return value


def load_json_strict(data):
    """Parse bytes as strict JSON. Returns (document, None) or (None, reason)."""
    if data.startswith(b"\xef\xbb\xbf"):
        return None, "file starts with a byte order mark"
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return None, "file is not valid UTF-8"
    try:
        document = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except RecursionError:
        return None, "JSON is nested too deeply"
    except ValueError as error:
        reason = "duplicate object key" if "duplicate" in str(error) else "not strict JSON"
        return None, reason
    if _nesting_exceeds(document, MAX_NESTING):
        # Newer Python versions parse very deep nesting without a RecursionError. The
        # format needs only a few levels, so anything deeper is rejected here, before
        # any recursive check walks the document.
        return None, "JSON is nested too deeply"
    return document, None


MAX_NESTING = 32


def _nesting_exceeds(document, limit):
    """True if containers are nested deeper than `limit`. Iterative, so depth can not crash it."""
    stack = [(document, 1)]
    while stack:
        value, depth = stack.pop()
        if isinstance(value, dict):
            children = value.values()
        elif isinstance(value, list):
            children = value
        else:
            continue
        if depth > limit:
            return True
        for child in children:
            if isinstance(child, (dict, list)):
                stack.append((child, depth + 1))
    return False


# --------------------------------------------------------------------------------------
# A small JSON Schema validator (the subset used by the result schema)
# --------------------------------------------------------------------------------------

_ANNOTATIONS = {"$schema", "$id", "$comment", "title", "description", "$defs"}
_ASSERTIONS = {
    "$ref",
    "type",
    "const",
    "enum",
    "pattern",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "minItems",
    "maxItems",
    "uniqueItems",
    "items",
    "properties",
    "required",
    "additionalProperties",
}
_TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}


def _json_type_matches(value, name):
    if name == "object":
        return isinstance(value, dict)
    if name == "array":
        return isinstance(value, list)
    if name == "string":
        return isinstance(value, str)
    if name == "boolean":
        return isinstance(value, bool)
    if name == "null":
        return value is None
    if isinstance(value, bool):
        return False
    if name == "number":
        return isinstance(value, (int, float))
    if name == "integer":
        return isinstance(value, int) or (isinstance(value, float) and value.is_integer())
    return False


def _json_equal(left, right):
    """Equality as JSON Schema defines it: true is not 1, but 1 equals 1.0."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return left == right


def _compile_pattern(pattern):
    # JSON Schema patterns follow ECMA-262, where "$" matches only at the very end.
    # Python's "$" also matches before a trailing line break, so translate it.
    if pattern.endswith("$") and not pattern.endswith("\\$"):
        pattern = pattern[:-1] + "\\Z"
    return re.compile(pattern)


def _escape_pointer(token):
    return str(token).replace("~", "~0").replace("/", "~1")


class SchemaValidator:
    """Validates instances against a schema that uses only the supported keywords."""

    def __init__(self, schema):
        self.root = schema
        self._patterns = {}
        self.property_names = set()
        self._check_schema(schema, "#")

    def _check_schema(self, schema, where):
        if not isinstance(schema, dict):
            raise SchemaError("%s: schema must be an object" % where)
        for keyword, value in schema.items():
            if keyword in _ANNOTATIONS:
                if keyword == "$defs":
                    for name, sub in value.items():
                        self._check_schema(sub, "%s/$defs/%s" % (where, name))
                continue
            if keyword not in _ASSERTIONS:
                raise SchemaError("%s: unsupported keyword %s" % (where, keyword))
            if keyword == "$ref":
                self._resolve(value)
            elif keyword == "type":
                names = value if isinstance(value, list) else [value]
                if not names or any(name not in _TYPES for name in names):
                    raise SchemaError("%s: unknown type" % where)
            elif keyword == "pattern":
                try:
                    self._patterns[value] = _compile_pattern(value)
                except re.error as error:
                    raise SchemaError("%s: bad pattern (%s)" % (where, error))
            elif keyword == "items":
                self._check_schema(value, where + "/items")
            elif keyword == "properties":
                for name, sub in value.items():
                    self.property_names.add(name)
                    self._check_schema(sub, "%s/properties/%s" % (where, name))
            elif keyword == "additionalProperties":
                if value is not False:
                    raise SchemaError("%s: additionalProperties must be false" % where)
            elif keyword == "required":
                if not isinstance(value, list) or not all(isinstance(k, str) for k in value):
                    raise SchemaError("%s: required must be a list of names" % where)
            elif keyword == "enum":
                if not isinstance(value, list) or not value:
                    raise SchemaError("%s: enum must be a non-empty list" % where)
            elif keyword == "uniqueItems":
                if not isinstance(value, bool):
                    raise SchemaError("%s: uniqueItems must be a boolean" % where)
            elif keyword in ("minLength", "maxLength", "minItems", "maxItems"):
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise SchemaError("%s: %s must be a non-negative integer" % (where, keyword))
            elif keyword in ("minimum", "maximum"):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise SchemaError("%s: %s must be a number" % (where, keyword))

    def _resolve(self, ref):
        prefix = "#/$defs/"
        if not isinstance(ref, str) or not ref.startswith(prefix):
            raise SchemaError("only local references to #/$defs/ are supported")
        target = self.root.get("$defs", {}).get(ref[len(prefix):])
        if not isinstance(target, dict):
            raise SchemaError("unresolved reference %s" % ref)
        return target

    def validate(self, instance):
        findings = []
        self._validate(instance, self.root, "", findings)
        return findings

    def _validate(self, value, schema, pointer, out):
        def fail(message):
            out.append(Finding("schema", pointer or "/", message))

        if "$ref" in schema:
            self._validate(value, self._resolve(schema["$ref"]), pointer, out)

        if "type" in schema:
            names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
            if not any(_json_type_matches(value, name) for name in names):
                fail("wrong type, expected %s" % " or ".join(names))
                return

        if "const" in schema and not _json_equal(value, schema["const"]):
            fail("value is not the required constant")
        if "enum" in schema and not any(_json_equal(value, item) for item in schema["enum"]):
            fail("value is not one of the allowed values")

        if isinstance(value, str):
            if "minLength" in schema and len(value) < schema["minLength"]:
                fail("string is too short")
            if "maxLength" in schema and len(value) > schema["maxLength"]:
                fail("string is too long")
            if "pattern" in schema and not self._patterns[schema["pattern"]].search(value):
                fail("string does not match the allowed pattern")

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in schema and value < schema["minimum"]:
                fail("number is below the minimum")
            if "maximum" in schema and value > schema["maximum"]:
                fail("number is above the maximum")

        if isinstance(value, list):
            if "minItems" in schema and len(value) < schema["minItems"]:
                fail("array has too few items")
            if "maxItems" in schema and len(value) > schema["maxItems"]:
                fail("array has too many items")
            if schema.get("uniqueItems"):
                for index, item in enumerate(value):
                    if any(_json_equal(item, earlier) for earlier in value[:index]):
                        fail("array items are not unique")
                        break
            if "items" in schema:
                for index, item in enumerate(value):
                    self._validate(item, schema["items"], "%s/%d" % (pointer, index), out)

        if isinstance(value, dict):
            properties = schema.get("properties", {})
            for name in schema.get("required", []):
                if name not in value:
                    out.append(
                        Finding("schema", "%s/%s" % (pointer, _escape_pointer(name)), "required field is missing")
                    )
            for name, item in value.items():
                child = "%s/%s" % (pointer, _escape_pointer(name))
                if name in properties:
                    self._validate(item, properties[name], child, out)
                elif schema.get("additionalProperties") is False:
                    # The name of an unknown field is untrusted, so it is not echoed.
                    out.append(Finding("schema", pointer or "/", "unknown field (not part of the format)"))


class ValidatorSet:
    """One SchemaValidator per readable format version, chosen by a file's schema_version."""

    def __init__(self, validators):
        if not validators:
            raise SchemaError("no schema loaded")
        self.validators = dict(validators)

    @classmethod
    def of(cls, validator):
        """Accepts a ValidatorSet, or a single SchemaValidator (then for its own version only)."""
        if isinstance(validator, cls):
            return validator
        return cls({schema_version_of(validator.root): validator})

    def for_document(self, document):
        """(version, validator) for a parsed document; unknown versions get the current schema."""
        version = document.get("schema_version") if isinstance(document, dict) else None
        if isinstance(version, str) and version in self.validators:
            return version, self.validators[version]
        if SCHEMA_VERSION in self.validators:
            return SCHEMA_VERSION, self.validators[SCHEMA_VERSION]
        only = sorted(self.validators)[-1]
        return only, self.validators[only]


def schema_version_of(schema):
    """The format version a result schema describes (its schema_version constant)."""
    try:
        version = schema["properties"]["schema_version"]["const"]
    except (KeyError, TypeError):
        raise SchemaError("the schema does not fix schema_version")
    if not isinstance(version, str):
        raise SchemaError("schema_version of the schema is not a string")
    return version


# --------------------------------------------------------------------------------------
# Private data
# --------------------------------------------------------------------------------------

# Each entry: (rule name, compiled pattern). The patterns are deliberately strict. A false
# alarm costs a submitter one question; a leaked address cannot be taken back.
_PRIVATE_VALUE_RULES = [
    (
        "private IPv4 address",
        re.compile(
            r"(?<![0-9.])(?:10\.[0-9]{1,3}|192\.168|172\.(?:1[6-9]|2[0-9]|3[01])|169\.254"
            r"|100\.(?:6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7]))\.[0-9]{1,3}\.[0-9]{1,3}(?![0-9])"
        ),
    ),
    (
        "local IPv6 address",
        re.compile(r"(?i)(?<![0-9a-z])(?:f[cd][0-9a-f]{2}|fe[89ab][0-9a-f]):[0-9a-f:]{2,}"),
    ),
    (
        "MAC address",
        re.compile(r"(?i)(?<![0-9a-f])(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}(?![0-9a-f])"),
    ),
    (
        "home directory path",
        re.compile(r"(?i)(?:/Users/|/home/|/root(?:/|$)|[a-z]:[\\/]+Users[\\/]|~[\\/])"),
    ),
    (
        "file system path",
        re.compile(
            r"(?i)(?:^|[\s=:(])(?:/(?:etc|var|opt|mnt|srv|tmp|data|media|run|usr|volumes|private)/"
            r"|[a-z]:\\|\\\\|\.\.[\\/])"
        ),
    ),
    (
        "local host name",
        re.compile(
            r"(?i)(?<![a-z0-9])[a-z0-9][a-z0-9-]*\.(?:local|localdomain|lan|home|internal|intranet"
            r"|corp|fritz\.box|home\.arpa|ts\.net)(?![a-z0-9-])"
        ),
    ),
    ("mail address or user@host", re.compile(r"[^\s@]@[^\s@]")),
    ("URL", re.compile(r"(?i)[a-z][a-z0-9+.-]*://")),
]

# Key names that would hold identifying data. Compared after lowercasing and removing
# separators. The schema already forbids unknown fields; this is a second, independent net.
_PRIVATE_KEY_NAMES = {
    "host",
    "hostname",
    "nodename",
    "fqdn",
    "domain",
    "user",
    "username",
    "login",
    "uid",
    "home",
    "homedir",
    "cwd",
    "pwd",
    "path",
    "modelpath",
    "binarypath",
    "ip",
    "ipaddress",
    "ipv4",
    "ipv6",
    "mac",
    "macaddress",
    "serial",
    "serialnumber",
    "uuid",
    "machineid",
    "email",
    "mail",
    "env",
    "environment",
    "cmdline",
    "ssid",
    "timezone",
    "locale",
    "token",
    "password",
    "secret",
    "apikey",
}

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")


def scan_private(document, known_keys=frozenset()):
    """Look at every key and every string value. Returns findings without the values.

    Positions are reported as JSON pointers. A key that the format does not define is
    untrusted text, so it appears in a pointer as "?" instead of by name.
    """
    findings = []

    def visit(value, pointer):
        if isinstance(value, dict):
            for key, item in value.items():
                normalised = re.sub(r"[^a-z0-9]", "", key.lower())
                if normalised in _PRIVATE_KEY_NAMES:
                    findings.append(
                        Finding("privacy", pointer or "/", "field name is reserved for identifying data")
                    )
                check_string(key, pointer or "/", "field name")
                token = _escape_pointer(key) if key in known_keys else "?"
                visit(item, "%s/%s" % (pointer, token))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, "%s/%d" % (pointer, index))
        elif isinstance(value, str):
            check_string(value, pointer or "/", "value")

    def check_string(text, pointer, what):
        if _CONTROL_CHARS.search(text):
            findings.append(Finding("privacy", pointer, "%s contains control or invisible characters" % what))
        for rule, pattern in _PRIVATE_VALUE_RULES:
            if pattern.search(text):
                findings.append(Finding("privacy", pointer, "%s looks like a %s" % (what, rule)))

    visit(document, "")
    return findings


# --------------------------------------------------------------------------------------
# Derived values (must stay in sync with docs/methodology.md and leaderboard/README.md)
# --------------------------------------------------------------------------------------

UNIT_BY_SCENARIO = {
    "decode-short": "tok/s",
    "decode-long": "tok/s",
    "decode-long-tail": "tok/s",
    "prefill-512": "tok/s",
    "prefill-8k": "tok/s",
    "ttft-chat": "ms",
    "start-warm": "ms",
    "start-cold": "ms",
    "memory-peak-rss": "MiB",
    "memory-peak-gpu": "MiB",
}
PARALLEL_USERS = (2, 4, 8, 16)
for _users in PARALLEL_USERS:
    for _suffix in ("total", "writing", "stream", "slowest"):
        UNIT_BY_SCENARIO["parallel-%d-%s" % (_users, _suffix)] = "tok/s"
    UNIT_BY_SCENARIO["parallel-%d-ttft-p95" % _users] = "ms"
REQUIRED_SCENARIOS = ("decode-short", "decode-long", "prefill-512", "prefill-8k")
# Scenarios that generate tokens: only these can carry draft statistics.
GENERATING_SCENARIOS = tuple(
    name for name, unit in UNIT_BY_SCENARIO.items()
    if unit == "tok/s" and name.startswith(("decode-", "parallel-"))
)
# Format 0.4: the scenarios that must carry each statement. Others must not carry it.
WRITING_SCENARIOS = ("decode-short", "decode-long", "decode-long-tail")
READING_SCENARIOS = ("prefill-512", "prefill-8k")
USERS_BY_SCENARIO = {"parallel-%d-total" % users: users for users in PARALLEL_USERS}
STATEMENTS = (
    ("origin", WRITING_SCENARIOS + tuple(USERS_BY_SCENARIO)),
    ("writing", WRITING_SCENARIOS),
    ("reading", READING_SCENARIOS),
    ("users", tuple(USERS_BY_SCENARIO)),
)
NOT_REPORTED = "not-reported"
# A cold reading scenario may find this share of its prompt in a cache (the chat template).
MAX_REUSED_PCT = 5.0
# A rate over a shorter time is closer to a peak than to a speed anybody would see.
SHORT_WINDOW_S = 1.0
SKIPPING_KINDS = ("skipped-experts", "skipped-layers")
_UPPER_BOUND_BY_UNIT = {
    "tok/s": 100000.0,  # far above anything memory bandwidth allows today
    "ms": 3600000.0,  # one hour
    "MiB": 16.0 * 1024 * 1024,  # 16 TiB
}
NOISY_CV_PCT = 5.0
ACCURACY_MEASURED_FIELDS = ("reference_tier", "reference_id", "reference_sha256", "corpus_sha256", "prefill", "decode")


def token_ids_digest(token_ids):
    """SHA-256 over the token ids as decimal numbers joined by commas, no spaces."""
    return hashlib.sha256(",".join(str(int(t)) for t in token_ids).encode("ascii")).hexdigest()


def result_id_for(document):
    """First 12 hex digits of SHA-256 over selected fields joined by line feeds.

    Only strings go in, so every language computes the same value. The identifier names
    a file and detects duplicates. It does not protect the measurements against changes.
    """
    parts = [
        "moe-result",
        document["schema_version"],
        document["created_utc"],
        document["submission"]["github"].lower(),
        document["challenge"]["value"],
        document["engine"]["name"],
        document["engine"]["version"],
        document["engine"]["binary_sha256"],
    ]
    parts.extend(item["sha256"] for item in document["model"]["files"])
    parts.extend([document["hardware"]["class_id"], document["settings"]["tier"]])
    parts.extend("%s=%s" % (item["name"], item["value"]) for item in document["settings"]["approximations"])
    parts.extend([document["determinism"]["kind"], document["determinism"]["sequence_sha256"]])
    if document["schema_version"] not in FORMATS_WITHOUT_CONDITIONS:
        # Two sessions that differ only in these give the same output.
        parts.extend([
            document["settings"]["rounding_class"],
            document["settings"]["context_lookup"],
            str(document["conditions"]["power_limit_w"]),
        ])
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:12]


def expected_relative_path(document):
    """Where a result file belongs, relative to the repository root."""
    day = document["created_utc"][:10].replace("-", "")
    return "%s/%s/%s/%s/%s-%s.json" % (
        RESULTS_DIR,
        document["hardware"]["class_id"],
        document["model"]["name"],
        document["engine"]["name"],
        day,
        document["result_id"],
    )


def summary_statistics(runs):
    """(median, min, max, coefficient of variation in percent) of the raw runs."""
    mean = statistics.fmean(runs)
    spread = statistics.stdev(runs) if len(runs) > 1 else 0.0
    cv_pct = (spread / mean * 100.0) if mean > 0 else 0.0
    return statistics.median(runs), min(runs), max(runs), cv_pct


def _close(reported, computed):
    """Reported statistics may be rounded: 0.1 % relative or 0.001 absolute."""
    return abs(reported - computed) <= max(1e-3, 1e-3 * abs(computed))


def parse_utc(text):
    try:
        parsed = datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None
    return parsed.replace(tzinfo=datetime.timezone.utc)


# --------------------------------------------------------------------------------------
# Consistency and plausibility (only called for documents that passed the schema)
# --------------------------------------------------------------------------------------


def mostly_copied(scenario):
    """True if more than half of the generated tokens were copied from the context."""
    origin = scenario.get("origin", NOT_REPORTED)
    return origin != NOT_REPORTED and origin["lookup"] * 2 > origin["generated"]


def check_statements(document, fail):
    """What format 0.4 states next to a speed: do the parts add up and fit together?"""
    if document["tool"]["suite_version"] == "0.1":
        fail("plausibility", "/tool/suite_version", "suite 0.1 did not measure what this format states")
    settings = document["settings"]
    by_series = {}
    for index, scenario in enumerate(document["scenarios"]):
        base = "/scenarios/%d" % index
        name = scenario["id"]
        by_series[(name, scenario["language"])] = scenario
        for statement, scenarios in STATEMENTS:
            if name in scenarios and statement not in scenario:
                fail("plausibility", "%s/%s" % (base, statement), "required for this scenario")
            elif name not in scenarios and statement in scenario:
                fail("plausibility", "%s/%s" % (base, statement), "does not belong to this scenario")
        origin = scenario.get("origin", NOT_REPORTED)
        if origin != NOT_REPORTED:
            if origin["mtp"] + origin["lookup"] + origin["normal"] != origin["generated"]:
                fail("stats", base + "/origin", "the parts do not add up to the generated tokens")
            if settings["context_lookup"] == "off" and origin["lookup"] > 0:
                fail("plausibility", base + "/origin/lookup", "tokens from lookup although lookup is stated as off")
        writing = scenario.get("writing", NOT_REPORTED)
        if NOT_REPORTED not in (origin, writing):
            if writing["reasoning"]["tokens"] + writing["answer"]["tokens"] != origin["generated"]:
                fail("stats", base + "/writing", "reasoning and answer do not add up to the generated tokens")
        reading = scenario.get("reading", NOT_REPORTED)
        if reading != NOT_REPORTED:
            if reading["cold"] + reading["reused"] != reading["prompt"]:
                fail("stats", base + "/reading", "cold and reused tokens do not add up to the prompt tokens")
            if reading["reused"] * 100.0 > MAX_REUSED_PCT * reading["prompt"]:
                fail("plausibility", base + "/reading/reused", "too many reused tokens for a cold scenario")
            effective, cold = reading["effective_tok_s"], scenario["median"]
            if effective < cold and not _close(effective, cold):
                fail("stats", base + "/reading/effective_tok_s", "is lower than the cold rate")
        users = scenario.get("users")
        if users is not None:
            if users["count"] != USERS_BY_SCENARIO.get(name, users["count"]):
                fail("plausibility", base + "/users/count", "is not the number of users of this scenario")
            if len(users["all_writing_s"]) != len(scenario["runs"]):
                fail("stats", base + "/users/all_writing_s", "needs one value per counted run")
            marks = set(scenario.get("marks", []))
            if min(users["all_writing_s"]) < SHORT_WINDOW_S and not marks & {"short-window", "not-simultaneous"}:
                fail("plausibility", base + "/marks", "users that hardly wrote at the same time must be marked")
    for (name, language), scenario in by_series.items():
        if name.endswith("-slowest"):
            median_user = by_series.get((name[: -len("slowest")] + "stream", language))
            slowest = scenario["median"]
            if median_user is not None and slowest > median_user["median"] and not _close(
                    slowest, median_user["median"]):
                fail("stats", "/scenarios", "the slowest user is faster than the median user")

    # Which parts of the model were computed: said once in words, once by the switches.
    kinds = {item["kind"] for item in settings["approximations"]}
    expected = False if kinds & set(SKIPPING_KINDS) else "unknown" if "unknown" in kinds else True
    if not _json_equal(settings["computes_full_model"], expected):
        fail("plausibility", "/settings/computes_full_model", "does not fit the kinds of the approximation switches")

    limit = document["conditions"]["power_limit_w"]
    profile_limit = document.get("device_profile", {}).get("power_limit_w")
    if profile_limit is not None and not _json_equal(limit, profile_limit):
        fail("plausibility", "/conditions/power_limit_w", "differs from the limit in the device profile")

    if document["submission"]["state"] in ("reproduced-1", "confirmed"):
        pointer = "/submission/state"
        if limit == "unknown" and document["submission"]["state"] == "confirmed":
            fail("state", pointer, "a session with an unknown power limit can not be confirmed")
        for scenario in document["scenarios"]:
            if (scenario["language"] == RANKED_LANGUAGE and scenario["id"] in REQUIRED_SCENARIOS
                    and "short-window" in scenario.get("marks", [])):
                fail("state", pointer, "a mandatory rate over less than a second can not be confirmed")
                break


def check_semantics(document, now):
    findings = []

    def fail(code, pointer, message):
        findings.append(Finding(code, pointer, message))

    # Identity
    if document["result_id"] != result_id_for(document):
        fail("id", "/result_id", "does not match the identifier derived from the content")
    if document["tool"]["suite_version"] not in SUPPORTED_SUITE_VERSIONS:
        fail("plausibility", "/tool/suite_version", "suite version is not known to this validator")

    # Time
    created = parse_utc(document["created_utc"])
    if created is None:
        fail("plausibility", "/created_utc", "not a real calendar date")
    else:
        if created < FORMAT_EPOCH:
            fail("plausibility", "/created_utc", "earlier than the first version of this format")
        if created > now + datetime.timedelta(hours=1):
            fail("plausibility", "/created_utc", "lies in the future")

    # Engine
    engine = document["engine"]
    if engine["build"]["official"] and engine["name"] != "moe":
        fail("plausibility", "/engine/build/official", "only the engine named moe can be an official build")
    if engine["name"] == "moe" and "adapter" in engine:
        fail("plausibility", "/engine/adapter", "the engine named moe needs no adapter")

    # Model
    names = [item["name"] for item in document["model"]["files"]]
    if len(set(names)) != len(names):
        fail("plausibility", "/model/files", "a file name appears more than once")
    hashes = [item["sha256"] for item in document["model"]["files"]]
    if len(set(hashes)) != len(hashes):
        fail("plausibility", "/model/files", "a file hash appears more than once")

    # Hardware and settings
    cpu = document["hardware"]["cpu"]
    if cpu["threads"] < cpu["cores"]:
        fail("plausibility", "/hardware/cpu/threads", "fewer threads than cores")
    if document["settings"]["threads"] > cpu["threads"]:
        fail("plausibility", "/settings/threads", "more engine threads than the CPU has")

    # Scenarios. From format 0.3 every scenario names its language, and a scenario may
    # appear once per language; format 0.2 had no language and counts as one series.
    has_language = document["schema_version"] != "0.2"
    seen = set()
    medians = {}
    for index, scenario in enumerate(document["scenarios"]):
        base = "/scenarios/%d" % index
        name = scenario["id"]
        language = scenario.get("language", RANKED_LANGUAGE)
        if (name, language) in seen:
            fail("plausibility", base + "/id", "scenario appears more than once in the same language")
        seen.add((name, language))
        if "draft" in scenario:
            if not scenario["draft"]:
                fail("plausibility", base + "/draft", "draft statistics without any value")
            if name not in GENERATING_SCENARIOS:
                fail("plausibility", base + "/draft", "draft statistics belong to scenarios that generate tokens")
        unit = UNIT_BY_SCENARIO[name]
        if scenario["unit"] != unit:
            fail("plausibility", base + "/unit", "wrong unit for this scenario")
        runs = [float(value) for value in scenario["runs"]]
        if any(not math.isfinite(value) or value <= 0 for value in runs):
            fail("plausibility", base + "/runs", "every run must be a positive finite number")
            continue
        if max(runs) > _UPPER_BOUND_BY_UNIT[unit]:
            fail("plausibility", base + "/runs", "value is beyond what is physically plausible")
        median, low, high, cv_pct = summary_statistics(runs)
        if language == RANKED_LANGUAGE:
            medians[name] = median
        if not _close(scenario["median"], median):
            fail("stats", base + "/median", "does not match the median of the raw runs")
        if not _close(scenario["min"], low):
            fail("stats", base + "/min", "does not match the smallest raw run")
        if not _close(scenario["max"], high):
            fail("stats", base + "/max", "does not match the largest raw run")
        if abs(scenario["cv_pct"] - cv_pct) > max(0.01, 1e-3 * cv_pct):
            fail("stats", base + "/cv_pct", "does not match the variation of the raw runs")
    for name in REQUIRED_SCENARIOS:
        if (name, RANKED_LANGUAGE) not in seen:
            if has_language:
                fail("plausibility", "/scenarios", "mandatory scenario %s has no English series" % name)
            else:
                fail("plausibility", "/scenarios", "mandatory scenario %s is missing" % name)
    if "memory-peak-rss" in medians:
        limit_mib = (document["hardware"]["memory"]["total_gib"] + 1) * 1024
        if medians["memory-peak-rss"] > limit_mib:
            fail("plausibility", "/scenarios", "peak process memory exceeds the stated total memory")

    # Tier and approximation switches belong together: 'exact' means none is set, and
    # anything else must say which ones are.
    settings = document["settings"]
    switches = [item["name"] for item in settings["approximations"]]
    if len(set(switches)) != len(switches):
        fail("plausibility", "/settings/approximations", "an approximation switch appears more than once")
    if settings["tier"] == "exact" and switches:
        fail("plausibility", "/settings/approximations", "tier exact can not have approximation switches")
    if settings["tier"] != "exact" and not switches:
        fail("plausibility", "/settings/approximations", "an empty list is only allowed with tier exact")

    # Accuracy: either measured on both paths with its reference, or not measured at all.
    accuracy = document["accuracy"]
    if accuracy["status"] == "measured":
        for name in ACCURACY_MEASURED_FIELDS:
            if name not in accuracy:
                fail("plausibility", "/accuracy/" + name, "required when accuracy is measured")
    elif len(accuracy) > 1:
        fail("plausibility", "/accuracy", "accuracy that is not measured must not carry values")

    # Deterministic run
    determinism = document["determinism"]
    if determinism["kind"] == "token-ids":
        if "token_ids" not in determinism:
            fail("plausibility", "/determinism/token_ids", "required when the kind is token-ids")
        elif determinism["sequence_sha256"] != token_ids_digest(determinism["token_ids"]):
            fail("stats", "/determinism/sequence_sha256", "does not match the token ids")
    elif "token_ids" in determinism:
        fail("plausibility", "/determinism/token_ids", "not allowed when the kind is text")

    # States that claim independent reproduction have preconditions.
    state = document["submission"]["state"]
    if state == "confirmed" and accuracy["status"] != "measured":
        fail("state", "/submission/state", "a result without measured accuracy can not be confirmed")
    if state in ("reproduced-1", "confirmed"):
        pointer = "/submission/state"
        if not document["conditions"]["quiet"]:
            fail("state", pointer, "a session on a busy system can not be confirmed")
        # 'unknown' is neither true nor false: it does not block, and it is shown.
        if document["conditions"]["throttled"] is True:
            fail("state", pointer, "a throttled session can not be confirmed")
        for scenario in document["scenarios"]:
            ranked = scenario.get("language", RANKED_LANGUAGE) == RANKED_LANGUAGE
            if ranked and scenario["id"] in REQUIRED_SCENARIOS and scenario["cv_pct"] > NOISY_CV_PCT:
                fail("state", pointer, "a session with a noisy mandatory scenario can not be confirmed")
                break

    if document["schema_version"] not in FORMATS_WITHOUT_CONDITIONS:
        check_statements(document, fail)

    return findings


def check_submission_rules(document, now, expect_submitter):
    """Rules for a file that is being submitted right now."""
    findings = []
    if document["schema_version"] != SCHEMA_VERSION:
        findings.append(
            Finding("schema", "/schema_version", "a new submission must use format %s" % SCHEMA_VERSION)
        )
    if document["submission"]["state"] != "submitted":
        findings.append(Finding("state", "/submission/state", "a new file must have the state submitted"))
    created = parse_utc(document["created_utc"])
    if created is not None and created < now - datetime.timedelta(days=SUBMISSION_MAX_AGE_DAYS):
        findings.append(
            Finding("plausibility", "/created_utc", "older than %d days" % SUBMISSION_MAX_AGE_DAYS)
        )
    if expect_submitter is not None:
        if document["submission"]["github"].lower() != expect_submitter.lower():
            findings.append(
                Finding("submitter", "/submission/github", "is not the account that opened the pull request")
            )
    return findings


# --------------------------------------------------------------------------------------
# Git helpers. Arguments are fixed or validated; nothing from a result file reaches a shell.
# --------------------------------------------------------------------------------------

_REVISION = re.compile(r"^(?:HEAD(?:\^[0-9]?|~[0-9]{1,3})?|[0-9a-f]{40})$")
_GITSHA = re.compile(r"^[0-9a-f]{40}$")


def _git(repo, *arguments):
    environment = dict(os.environ)
    environment.update({"GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C", "GIT_OPTIONAL_LOCKS": "0"})
    try:
        return subprocess.run(
            ["git", "-C", repo] + list(arguments),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=environment,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise UsageError("git could not be run: %s" % type(error).__name__)


def changed_files(repo, base):
    """[(status letter, path)] between base and HEAD, renames shown as delete plus add."""
    if not _REVISION.match(base):
        raise UsageError("--diff expects HEAD, HEAD^, HEAD~N or a full commit hash")
    done = _git(repo, "diff", "--name-status", "-z", "--no-renames", base, "HEAD", "--")
    if done.returncode != 0:
        raise UsageError("git diff failed; is %s part of the fetched history?" % base)
    fields = done.stdout.split(b"\0")
    changes = []
    for position in range(0, len(fields) - 1, 2):
        status = fields[position].decode("ascii", errors="replace")[:1]
        path = fields[position + 1].decode("utf-8", errors="replace")
        changes.append((status, path))
    return changes


def file_at_revision(repo, revision, path):
    done = _git(repo, "show", "%s:%s" % (revision, path))
    return done.stdout if done.returncode == 0 else None


def check_challenge(document, challenge_repo, now, is_submission):
    """The challenge must be a commit of the main history and recent at session time."""
    value = document["challenge"]["value"]
    pointer = "/challenge/value"
    if not _GITSHA.match(value):
        return []
    if _git(challenge_repo, "cat-file", "-e", value + "^{commit}").returncode != 0:
        return [Finding("challenge", pointer, "is not a commit of this repository")]
    if _git(challenge_repo, "merge-base", "--is-ancestor", value, "HEAD").returncode != 0:
        return [Finding("challenge", pointer, "is not part of the history of the main branch")]
    shown = _git(challenge_repo, "show", "-s", "--format=%ct", value)
    try:
        committed = datetime.datetime.fromtimestamp(int(shown.stdout.strip()), tz=datetime.timezone.utc)
    except ValueError:
        raise UsageError("could not read the date of the challenge commit")
    findings = []
    limit = datetime.timedelta(days=CHALLENGE_MAX_AGE_DAYS)
    created = parse_utc(document["created_utc"])
    if created is not None:
        # created_utc is truncated to the hour, so it may be up to an hour "early".
        if created + datetime.timedelta(hours=1) < committed:
            findings.append(Finding("challenge", pointer, "is newer than the session it belongs to"))
        if created - committed > limit:
            findings.append(
                Finding("challenge", pointer, "was older than %d days when the session ran" % CHALLENGE_MAX_AGE_DAYS)
            )
    if is_submission and now - committed > limit:
        findings.append(Finding("challenge", pointer, "is older than %d days now" % CHALLENGE_MAX_AGE_DAYS))
    return findings


# --------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------


def read_result_file(path, max_bytes):
    """Returns (bytes, None) or (None, reason). Refuses links and special files."""
    try:
        info = os.lstat(path)
    except OSError:
        return None, "file can not be read"
    if stat.S_ISLNK(info.st_mode):
        return None, "symbolic links are not accepted"
    if not stat.S_ISREG(info.st_mode):
        return None, "not a regular file"
    if info.st_size > max_bytes:
        return None, "file is larger than %d bytes" % max_bytes
    if info.st_size == 0:
        return None, "file is empty"
    try:
        with open(path, "rb") as handle:
            data = handle.read(max_bytes + 1)
    except OSError:
        return None, "file can not be read"
    if len(data) > max_bytes:
        return None, "file is larger than %d bytes" % max_bytes
    return data, None


def validate_bytes(data, validator, now, relative_path=None, submission=False, expect_submitter=None,
                   challenge_repo=None):
    """All checks for one file's content. Returns (document or None, findings)."""
    document, reason = load_json_strict(data)
    if reason is not None:
        return None, [Finding("file", "/", reason)]
    if isinstance(document, dict):
        version = document.get("schema_version")
        if isinstance(version, str) and version in RETIRED_SCHEMA_VERSIONS:
            return None, [
                Finding("schema", "/schema_version", "this format version is no longer accepted; use format %s"
                        % SCHEMA_VERSION)
            ]
    _, schema_validator = ValidatorSet.of(validator).for_document(document)
    findings = list(schema_validator.validate(document))
    findings.extend(scan_private(document, schema_validator.property_names))
    if any(finding.code == "schema" for finding in findings):
        # Later checks rely on the structure the schema guarantees.
        return None, findings
    findings.extend(check_semantics(document, now))
    if relative_path is not None and relative_path != expected_relative_path(document):
        findings.append(Finding("path", "/", "file name or directory does not match the content"))
    if submission:
        findings.extend(check_submission_rules(document, now, expect_submitter))
    if challenge_repo is not None:
        findings.extend(check_challenge(document, challenge_repo, now, submission))
    return document, findings


def only_state_differs(old_document, new_document):
    """True if two documents are equal apart from submission.state."""

    def without_state(document):
        copy = json.loads(json.dumps(document))
        if isinstance(copy, dict) and isinstance(copy.get("submission"), dict):
            copy["submission"].pop("state", None)
        return copy

    return _json_equal(without_state(old_document), without_state(new_document))


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------

_UNSAFE_OUTPUT = re.compile(r"[^A-Za-z0-9 ._/+=,:;()%\[\]-]")


def safe_text(text, limit=160):
    """Make an untrusted string harmless for a public CI log."""
    cleaned = _UNSAFE_OUTPUT.sub("?", str(text))
    return cleaned if len(cleaned) <= limit else cleaned[:limit] + "..."


class Report:
    def __init__(self, stream):
        self.stream = stream
        self.checked = 0
        self.failed = 0

    def add(self, label, findings):
        self.checked += 1
        if findings:
            self.failed += 1
            self.stream.write("FAIL  %s\n" % safe_text(label))
            for finding in findings:
                self.stream.write(
                    "      [%s] %s: %s\n"
                    % (safe_text(finding.code, 20), safe_text(finding.pointer, 120), safe_text(finding.message))
                )
        else:
            self.stream.write("ok    %s\n" % safe_text(label))

    def finish(self):
        self.stream.write("checked %d, failed %d\n" % (self.checked, self.failed))
        return 1 if self.failed else 0


def _is_result_path(path):
    return path == RESULTS_DIR or path.startswith(RESULTS_DIR + "/")


def run_all(repo, validator, now, options, report):
    root = os.path.join(repo, *RESULTS_DIR.split("/"))
    if not os.path.isdir(root):
        raise UsageError("%s not found in the repository" % RESULTS_DIR)
    seen_ids = {}
    for directory, subdirectories, files in os.walk(root, followlinks=False):
        subdirectories.sort()
        for name in sorted(subdirectories):
            if os.path.islink(os.path.join(directory, name)):
                report.add(os.path.relpath(os.path.join(directory, name), repo), [
                    Finding("file", "/", "symbolic links are not accepted")
                ])
        for name in sorted(files):
            full = os.path.join(directory, name)
            relative = os.path.relpath(full, repo).replace(os.sep, "/")
            if relative == RESULTS_DIR + "/.gitkeep":
                continue
            data, reason = read_result_file(full, options.max_bytes)
            if reason is not None:
                report.add(relative, [Finding("file", "/", reason)])
                continue
            document, findings = validate_bytes(
                data, validator, now, relative_path=relative, challenge_repo=options.challenge_repo
            )
            if document is not None:
                identifier = document["result_id"]
                if identifier in seen_ids:
                    findings.append(Finding("id", "/result_id", "identifier is used by another file"))
                seen_ids[identifier] = relative
            report.add(relative, findings)


def run_diff(repo, validator, now, options, report):
    changes = changed_files(repo, options.diff)
    result_changes = [(status, path) for status, path in changes if _is_result_path(path)]
    other_changes = [path for status, path in changes if not _is_result_path(path)]
    if not result_changes:
        report.stream.write("no changes under %s\n" % RESULTS_DIR)
        return
    if options.submission and other_changes:
        report.add(
            "(pull request)",
            [Finding("diff", "/", "a submission may only add files under %s; %d other file(s) changed"
                     % (RESULTS_DIR, len(other_changes)))],
        )
    for status, path in sorted(result_changes, key=lambda change: change[1]):
        if path == RESULTS_DIR + "/.gitkeep":
            continue
        full = os.path.join(repo, *path.split("/"))
        if status == "D":
            report.add(path, [Finding("diff", "/", "result files are never deleted; withdraw by state instead")])
            continue
        if status not in ("A", "M"):
            report.add(path, [Finding("diff", "/", "unsupported kind of change")])
            continue
        if status == "M" and options.submission:
            report.add(path, [Finding("diff", "/", "a submission may not change an existing result file")])
            continue
        data, reason = read_result_file(full, options.max_bytes)
        if reason is not None:
            report.add(path, [Finding("file", "/", reason)])
            continue
        document, findings = validate_bytes(
            data,
            validator,
            now,
            relative_path=path,
            submission=options.submission and status == "A",
            expect_submitter=options.expect_submitter,
            challenge_repo=options.challenge_repo,
        )
        if status == "M" and document is not None:
            before_bytes = file_at_revision(repo, options.diff, path)
            before, _ = load_json_strict(before_bytes) if before_bytes else (None, "missing")
            if before is None or not only_state_differs(before, document):
                findings.append(
                    Finding("diff", "/", "merged result files are immutable except for submission.state")
                )
        report.add(path, findings)


def run_files(repo, validator, now, options, report):
    results_root = os.path.realpath(os.path.join(repo, *RESULTS_DIR.split("/")))
    for path in options.files:
        data, reason = read_result_file(path, options.max_bytes)
        if reason is not None:
            report.add(path, [Finding("file", "/", reason)])
            continue
        relative = None
        real = os.path.realpath(path)
        if real.startswith(results_root + os.sep):
            relative = os.path.relpath(real, os.path.realpath(repo)).replace(os.sep, "/")
        _, findings = validate_bytes(
            data,
            validator,
            now,
            relative_path=relative,
            submission=options.submission,
            expect_submitter=options.expect_submitter,
            challenge_repo=options.challenge_repo,
        )
        report.add(path, findings)


def load_validators(schema_dir):
    """A ValidatorSet with the schema of every readable format version from `schema_dir`."""
    validators = {}
    for version in READABLE_SCHEMA_VERSIONS:
        path = os.path.join(schema_dir, "result-%s.schema.json" % version)
        validator = load_validator(path)
        try:
            declared = schema_version_of(validator.root)
        except SchemaError as error:
            raise UsageError("schema file is broken: %s" % error)
        if declared != version:
            raise UsageError("schema file for format %s describes format %s" % (version, declared))
        validators[version] = validator
    return ValidatorSet(validators)


def load_validator(schema_path):
    try:
        with open(schema_path, "rb") as handle:
            schema, reason = load_json_strict(handle.read())
    except OSError:
        raise UsageError("schema file can not be read")
    if reason is not None:
        raise UsageError("schema file is broken: %s" % reason)
    try:
        return SchemaValidator(schema)
    except SchemaError as error:
        raise UsageError("schema uses something this validator does not support: %s" % error)


def parse_arguments(argv):
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description="Validate MoE leaderboard result files (schema, consistency, plausibility, private data).",
    )
    parser.add_argument("files", nargs="*", help="result files to check")
    parser.add_argument("--all", action="store_true", help="check every file under leaderboard/results/")
    parser.add_argument("--diff", metavar="REV", help="check what changed between REV and HEAD (needs git)")
    parser.add_argument(
        "--repo",
        default=os.path.normpath(os.path.join(here, "..", "..")),
        help="repository that holds the result files (default: the one this script is in)",
    )
    parser.add_argument(
        "--schema-dir",
        default=os.path.join(here, "..", "schema"),
        help="directory with the result-<version>.schema.json files (default: next to this script)",
    )
    parser.add_argument("--submission", action="store_true", help="apply the rules for new submissions")
    parser.add_argument("--expect-submitter", metavar="LOGIN", help="account that must match submission.github")
    parser.add_argument("--challenge-repo", metavar="DIR", help="clone with full history to verify challenge commits")
    parser.add_argument("--max-bytes", type=int, default=MAX_BYTES_DEFAULT, help="size limit per file")
    parser.add_argument("--now", metavar="UTC", help="pretend it is this time, e.g. 2027-01-15T12:00:00Z (for tests)")
    options = parser.parse_args(argv)

    modes = int(bool(options.files)) + int(options.all) + int(options.diff is not None)
    if modes != 1:
        parser.error("give exactly one of: FILE..., --all, --diff REV")
    if options.expect_submitter is not None and not options.submission:
        parser.error("--expect-submitter needs --submission")
    if options.expect_submitter is not None and not re.match(
        r"^[A-Za-z0-9](-?[A-Za-z0-9]){0,38}(\[bot\])?$", options.expect_submitter
    ):
        parser.error("--expect-submitter is not a GitHub login")
    if options.max_bytes < 1 or options.max_bytes > 16 * 1024 * 1024:
        parser.error("--max-bytes is out of range")
    return options


def main(argv=None):
    options = parse_arguments(sys.argv[1:] if argv is None else argv)
    try:
        if options.now is not None:
            now = parse_utc(options.now)
            if now is None:
                raise UsageError("--now must look like 2027-01-15T12:00:00Z")
        else:
            now = datetime.datetime.now(datetime.timezone.utc)
        validator = load_validators(options.schema_dir)
        report = Report(sys.stdout)
        if options.all:
            run_all(options.repo, validator, now, options, report)
        elif options.diff is not None:
            run_diff(options.repo, validator, now, options, report)
        else:
            run_files(options.repo, validator, now, options, report)
        return report.finish()
    except UsageError as error:
        sys.stderr.write("error: %s\n" % safe_text(error, 300))
        return 2


if __name__ == "__main__":
    sys.exit(main())

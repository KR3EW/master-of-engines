"""Tests for leaderboard/tools/validate.py.

Run from the repository root:

    python3 -m unittest discover -s leaderboard/tools/tests -t leaderboard/tools -v

Strings that look like private data (addresses, home directories, host names) are put
together at run time, so that this file itself contains none of them.
"""

import contextlib
import copy
import datetime
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import examples  # noqa: E402
import validate  # noqa: E402

SCHEMA_DIR = os.path.join(TOOLS, "..", "schema")
SCHEMA_PATH = os.path.join(SCHEMA_DIR, "result-0.4.schema.json")
SCHEMA_PATH_0_3 = os.path.join(SCHEMA_DIR, "result-0.3.schema.json")
SCHEMA_PATH_0_2 = os.path.join(SCHEMA_DIR, "result-0.2.schema.json")
NOW = datetime.datetime(2026, 12, 21, 12, 0, 0, tzinfo=datetime.timezone.utc)
NOW_TEXT = "2026-12-21T12:00:00Z"
HAVE_GIT = shutil.which("git") is not None


def load_schema(path=SCHEMA_PATH):
    with open(path, "rb") as handle:
        return json.loads(handle.read().decode("utf-8"))


def new_validator():
    """The validators of every readable format, as the command line loads them."""
    return validate.load_validators(SCHEMA_DIR)


def check(document, **options):
    """Validate a document given as a Python object. Returns the set of finding codes."""
    data = json.dumps(document).encode("utf-8")
    _, findings = validate.validate_bytes(data, new_validator(), NOW, **options)
    return {finding.code for finding in findings}, findings


def run_cli(*arguments):
    """Run the command line in-process. Returns (exit status, stdout)."""
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(io.StringIO()):
        try:
            status = validate.main(list(arguments))
        except SystemExit as stop:  # argparse
            status = stop.code
    return status, stream.getvalue()


def join(*parts, **options):
    return options.get("sep", ".").join(parts)


class ExampleFiles(unittest.TestCase):
    def test_files_on_disk_match_the_generator(self):
        generated = examples.generated_files()
        on_disk = set()
        for directory, _, files in os.walk(examples.EXAMPLES_DIR):
            for name in files:
                relative = os.path.relpath(os.path.join(directory, name), examples.EXAMPLES_DIR)
                on_disk.add(relative.replace(os.sep, "/"))
        self.assertEqual(on_disk, set(generated), "run: python3 leaderboard/tools/tests/examples.py --write")
        for relative, content in generated.items():
            with open(os.path.join(examples.EXAMPLES_DIR, *relative.split("/")), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), content, relative)

    def test_valid_examples_pass(self):
        for name in examples.VALID:
            path = os.path.join(examples.EXAMPLES_DIR, "valid", name + ".json")
            status, output = run_cli("--now", NOW_TEXT, path)
            self.assertEqual(status, 0, output)
            self.assertIn("ok    ", output)

    def test_invalid_examples_fail_for_the_expected_reason(self):
        for name, (_, expected_codes) in examples.INVALID.items():
            path = os.path.join(examples.EXAMPLES_DIR, "invalid", name + ".json")
            with open(path, "rb") as handle:
                _, findings = validate.validate_bytes(handle.read(), new_validator(), NOW)
            self.assertEqual({finding.code for finding in findings}, expected_codes, name)
            status, _ = run_cli("--now", NOW_TEXT, path)
            self.assertEqual(status, 1, name)

    def test_duplicate_key_is_rejected(self):
        path = os.path.join(examples.EXAMPLES_DIR, "invalid", "duplicate-key.json")
        with open(path, "rb") as handle:
            _, findings = validate.validate_bytes(handle.read(), new_validator(), NOW)
        self.assertEqual([(f.code, f.message) for f in findings], [("file", "duplicate object key")])

    def test_examples_are_marked_as_synthetic(self):
        for name, build in examples.VALID.items():
            document = build()
            self.assertEqual(document.get("notes", examples.NOTE), examples.NOTE, name)
            self.assertEqual(document["submission"]["github"], "example-user", name)
            self.assertTrue(document["hardware"]["class_id"].startswith("example-"), name)
            self.assertTrue(document["model"]["name"].startswith("example-"), name)


class SchemaSubset(unittest.TestCase):
    def test_schema_uses_only_supported_keywords(self):
        for path in (SCHEMA_PATH, SCHEMA_PATH_0_3, SCHEMA_PATH_0_2):
            validate.SchemaValidator(load_schema(path))  # raises SchemaError otherwise
        self.assertEqual(sorted(new_validator().validators), ["0.2", "0.3", "0.4"])

    def test_unsupported_keyword_is_refused(self):
        for broken in (
            {"type": "object", "patternProperties": {}},
            {"type": "object", "additionalProperties": True},
            {"oneOf": [{"type": "string"}]},
            {"$ref": "https://example.invalid/other.json"},
            {"$ref": "#/$defs/missing"},
            {"type": "text"},
            {"pattern": "("},
        ):
            with self.assertRaises(validate.SchemaError, msg=str(broken)):
                validate.SchemaValidator(broken)

    def test_every_object_in_the_schema_is_closed(self):
        def walk(node, where):
            if isinstance(node, dict):
                if "object" in str(node.get("type")):
                    self.assertIs(node.get("additionalProperties"), False, where)
                for key, value in node.items():
                    walk(value, where + "/" + key)
            elif isinstance(node, list):
                for index, value in enumerate(node):
                    walk(value, "%s/%d" % (where, index))

        walk(load_schema(), "#")
        walk(load_schema(SCHEMA_PATH_0_2), "#")

    def test_required_fields_of_the_task(self):
        schema = load_schema()
        for name in ("accuracy", "scenarios", "engine", "model", "hardware", "settings", "submission"):
            self.assertIn(name, schema["required"])
        properties = schema["properties"]
        self.assertEqual(properties["accuracy"]["properties"]["reference_tier"], {"const": "exact"})
        self.assertEqual(properties["accuracy"]["required"], ["status"])
        self.assertIn("approximations", properties["settings"]["required"])
        self.assertIn("kind", properties["determinism"]["required"])
        self.assertEqual(properties["conditions"]["properties"]["throttled"]["enum"], [True, False, "unknown"])
        self.assertIn("runs", properties["scenarios"]["items"]["required"])
        for name in ("commit", "binary_sha256"):
            self.assertIn(name, properties["engine"]["required"])
        self.assertIn("sha256", properties["model"]["properties"]["files"]["items"]["required"])
        self.assertIn("class_id", properties["hardware"]["required"])
        self.assertEqual(properties["settings"]["properties"]["tier"]["enum"], ["exact", "fast"])
        self.assertIn("tier", properties["settings"]["required"])
        self.assertIn("state", properties["submission"]["required"])

    def test_no_string_field_is_named_like_a_credential(self):
        # Secret scanners flag "<something>token<something>": "<long random-looking string>".
        # Result files are full of hashes, so no string field may carry such a name.
        suspicious = ("key", "token", "secret", "auth", "access", "passw", "credential", "creds", "api")

        def walk(node):
            if not isinstance(node, dict):
                return
            for name, sub in node.get("properties", {}).items():
                holds_text = (
                    sub.get("type") == "string"
                    or "$ref" in sub
                    or isinstance(sub.get("const"), str)
                    or any(isinstance(item, str) for item in sub.get("enum", []))
                )
                if holds_text:
                    self.assertFalse(any(word in name.lower() for word in suspicious), name)
                walk(sub)
            for sub in node.get("$defs", {}).values():
                walk(sub)
            if isinstance(node.get("items"), dict):
                walk(node["items"])

        walk(load_schema())
        walk(load_schema(SCHEMA_PATH_0_2))

    def test_types(self):
        validator = validate.SchemaValidator(
            {"type": "object", "additionalProperties": False, "properties": {"n": {"type": "integer"}}}
        )
        self.assertEqual(validator.validate({"n": 16}), [])
        self.assertEqual(validator.validate({"n": 16.0}), [])
        self.assertNotEqual(validator.validate({"n": 16.5}), [])
        self.assertNotEqual(validator.validate({"n": True}), [])
        self.assertNotEqual(validator.validate({"n": "16"}), [])
        self.assertNotEqual(validator.validate([]), [])

    def test_const_false_does_not_accept_zero(self):
        validator = validate.SchemaValidator({"const": False})
        self.assertEqual(validator.validate(False), [])
        self.assertNotEqual(validator.validate(0), [])

    def test_pattern_end_anchor_rejects_trailing_line_break(self):
        document = examples.base_document()
        document["software"]["kernel"] = "6.0.0-example\n"
        codes, _ = check(document)
        self.assertIn("schema", codes)

    def test_agrees_with_the_jsonschema_package_if_installed(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is not installed (optional cross-check)")
        documents = [build() for build in examples.VALID.values()]
        documents += [examples.invalid_document(name) for name in examples.INVALID]
        documents += [[], "text", 5, None, {}]
        for path in (SCHEMA_PATH, SCHEMA_PATH_0_3, SCHEMA_PATH_0_2):
            schema = load_schema(path)
            jsonschema.Draft202012Validator.check_schema(schema)
            reference = jsonschema.Draft202012Validator(schema)
            ours = validate.SchemaValidator(schema)
            for position, document in enumerate(documents):
                expected = not reference.is_valid(document)
                got = bool(ours.validate(document))
                self.assertEqual(got, expected, "%s, document %d" % (os.path.basename(path), position))


class Consistency(unittest.TestCase):
    def test_base_document_has_no_findings(self):
        codes, findings = check(examples.base_document())
        self.assertEqual(codes, set(), findings)

    def test_a_single_schema_validator_is_still_accepted(self):
        # Callers that pass one SchemaValidator get exactly that format.
        single = validate.SchemaValidator(load_schema())
        _, findings = validate.validate_bytes(json.dumps(examples.base_document()).encode(), single, NOW)
        self.assertEqual(findings, [])

    def test_rounded_statistics_are_accepted_but_wrong_ones_are_not(self):
        document = examples.base_document()
        document["scenarios"][0]["median"] += 0.0004
        self.assertEqual(check(document)[0], set())
        document["scenarios"][0]["median"] += 0.5
        self.assertEqual(check(document)[0], {"stats"})

    def test_cv_is_recomputed(self):
        document = examples.base_document()
        document["scenarios"][0]["cv_pct"] = 0.0
        self.assertEqual(check(document)[0], {"stats"})

    def test_zero_run_is_rejected(self):
        document = examples.base_document()
        document["scenarios"][0]["runs"][0] = 0
        self.assertIn("plausibility", check(document)[0])

    def test_absurd_speed_is_rejected(self):
        document = examples.base_document()
        document["scenarios"][0]["runs"] = [500000.0] * 5
        examples.finalise(document)
        self.assertEqual(check(document)[0], {"plausibility"})

    def test_memory_above_total_is_rejected(self):
        document = examples.base_document()
        for item in document["scenarios"]:
            if item["id"] == "memory-peak-rss":
                item["runs"] = [70000] * 5
        examples.finalise(document)
        self.assertEqual(check(document)[0], {"plausibility"})

    def test_result_id_depends_on_the_submitter_case_insensitively(self):
        document = examples.base_document()
        upper = copy.deepcopy(document)
        upper["submission"]["github"] = "Example-User"
        self.assertEqual(validate.result_id_for(document), validate.result_id_for(upper))
        other = copy.deepcopy(document)
        other["submission"]["github"] = "another-user"
        self.assertNotEqual(validate.result_id_for(document), validate.result_id_for(other))

    def test_token_digest_definition(self):
        # Decimal numbers joined by commas, no spaces, no brackets.
        self.assertEqual(validate.token_ids_digest([1, 2, 3]), hashlib.sha256(b"1,2,3").hexdigest())
        self.assertEqual(validate.token_ids_digest([7.0]), hashlib.sha256(b"7").hexdigest())

    def test_unknown_suite_version(self):
        document = examples.base_document()
        document["tool"]["suite_version"] = "9.9"
        self.assertEqual(check(document)[0], {"plausibility"})

    def test_suite_with_the_writing_scenarios_is_known_and_the_one_before_stays_valid(self):
        for version in ("0.2", "0.3"):
            document = examples.base_document()
            document["tool"]["suite_version"] = version
            self.assertEqual(check(document)[0], set(), version)

    def test_writing_scenarios_have_no_place_in_the_format(self):
        document = examples.base_document()
        document["scenarios"][0]["id"] = "write-code"
        self.assertIn("schema", check(document)[0])

    def test_confirmed_needs_calm_scenarios(self):
        document = examples.base_document()
        document["submission"]["state"] = "confirmed"
        self.assertEqual(check(document)[0], set())
        document["scenarios"][0]["runs"] = [10.0, 12.0, 8.0, 11.0, 9.0]
        examples.finalise(document)
        self.assertEqual(check(document)[0], {"state"})

    def test_path_must_match_content(self):
        document = examples.base_document()
        good = validate.expected_relative_path(document)
        self.assertRegex(good, r"^leaderboard/results/example-chip-64g/example-model/moe/20261220-[0-9a-f]{12}\.json$")
        self.assertEqual(check(document, relative_path=good)[0], set())
        self.assertEqual(check(document, relative_path=good.replace("/moe/", "/other/"))[0], {"path"})


class StrictFiles(unittest.TestCase):
    def test_not_json(self):
        for data in (b"", b"{", b"[1,]", b"{'a': 1}", b"\xff\xfe{}", b"\xef\xbb\xbf{}", b'{"a": NaN}', b'{"a": Infinity}'):
            _, findings = validate.validate_bytes(data, new_validator(), NOW)
            self.assertEqual({f.code for f in findings}, {"file"}, data)

    def test_numbers_out_of_range(self):
        _, findings = validate.validate_bytes(b'{"a": 1e999}', new_validator(), NOW)
        self.assertEqual({f.code for f in findings}, {"file"})

    def test_random_damage_never_crashes_the_validator(self):
        junk = [None, True, False, 0, -1, 1.5, 1e300, 10**30, "", "x" * 2000, [], {}, [[]], {"a": {}}, "0" * 64]
        generator = random.Random(20261220)
        validator = new_validator()

        def damage(node):
            if isinstance(node, dict) and node and generator.random() < 0.7:
                key = generator.choice(sorted(node))
                choice = generator.random()
                if choice < 0.2:
                    del node[key]
                elif choice < 0.6:
                    node[key] = copy.deepcopy(generator.choice(junk))
                else:
                    damage(node[key])
            elif isinstance(node, list) and node and generator.random() < 0.7:
                index = generator.randrange(len(node))
                choice = generator.random()
                if choice < 0.2:
                    del node[index]
                elif choice < 0.6:
                    node[index] = copy.deepcopy(generator.choice(junk))
                else:
                    damage(node[index])

        clean = 0
        for _ in range(1500):
            document = examples.base_document()
            for _ in range(generator.randint(1, 3)):
                damage(document)
            data = json.dumps(document).encode("utf-8")
            _, findings = validate.validate_bytes(
                data, validator, NOW, relative_path="leaderboard/results/x.json", submission=True,
                expect_submitter="example-user",
            )
            clean += not findings
        self.assertLess(clean, 1500)

    def test_deep_nesting_does_not_crash(self):
        data = b"[" * 100000 + b"]" * 100000
        _, findings = validate.validate_bytes(data, new_validator(), NOW)
        self.assertTrue(findings)

    def test_size_limit_and_special_files(self):
        with tempfile.TemporaryDirectory() as directory:
            big = os.path.join(directory, "big.json")
            with open(big, "wb") as handle:
                handle.write(b" " * 2000)
            self.assertEqual(validate.read_result_file(big, 1000)[1], "file is larger than 1000 bytes")
            empty = os.path.join(directory, "empty.json")
            open(empty, "wb").close()
            self.assertEqual(validate.read_result_file(empty, 1000)[1], "file is empty")
            link = os.path.join(directory, "link.json")
            try:
                os.symlink(big, link)
            except OSError:
                return
            self.assertEqual(validate.read_result_file(link, 10000)[1], "symbolic links are not accepted")
            self.assertEqual(validate.read_result_file(directory, 10000)[1], "not a regular file")


class PrivateData(unittest.TestCase):
    """Private-looking strings are built from pieces; see the module docstring."""

    def private_samples(self):
        slash = "/"
        return {
            "home network address": join("192", "168", "1", "20"),
            "ten network address": join("10", "0", "0", "5"),
            "172 network address": join("172", "16", "4", "2"),
            "carrier grade nat address": join("100", "100", "20", "30"),
            "link local address": join("169", "254", "1", "1"),
            "unique local ipv6": join("fd12", "3456", "789a", "", "1", sep=":"),
            "link local ipv6": join("fe80", "", "1", sep=":"),
            "mac address": join("00", "1b", "44", "11", "3a", "b7", sep=":"),
            "mac home directory": slash + "Users" + slash + "someone" + slash + "models",
            "linux home directory": slash + "home" + slash + "someone" + slash + "models",
            "root home directory": slash + "root" + slash + "models",
            "windows home directory": "C:" + "\\" + "Users" + "\\" + "someone",
            "tilde path": "~" + slash + "models",
            "system path": slash + "mnt" + slash + "tank" + slash + "models",
            "parent path": ".." + slash + "models",
            "mdns host name": join("workstation", "local"),
            "lan host name": join("nas", "lan"),
            "router host name": join("box", "fritz", "box"),
            "tailnet host name": join("machine", "tail1234", "ts", "net"),
            "mail address": "someone" + "@" + join("example", "org"),
            "ssh target": "someone" + "@" + "machine",
            "url": "https:" + slash + slash + join("example", "org") + slash + "x",
        }

    def test_private_values_are_found_wherever_they_are(self):
        for label, sample in self.private_samples().items():
            for place in ("notes", "kernel", "cpu", "flag", "driver"):
                document = examples.base_document()
                if place == "notes":
                    document["notes"] = "see " + sample
                elif place == "kernel":
                    document["software"]["kernel"] = sample
                elif place == "cpu":
                    document["hardware"]["cpu"]["model"] = "Example " + sample
                elif place == "flag":
                    document["settings"]["flags"] = ["--model=" + sample]
                else:
                    document["software"]["drivers"][0]["version"] = sample
                codes, _ = check(document)
                self.assertIn("privacy", codes, "%s in %s" % (label, place))

    def test_private_values_are_never_printed(self):
        for label, sample in self.private_samples().items():
            document = examples.base_document()
            document["notes"] = sample
            document[sample] = sample
            with tempfile.TemporaryDirectory() as directory:
                path = os.path.join(directory, "x.json")
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(document, handle)
                status, output = run_cli("--now", NOW_TEXT, path)
            self.assertEqual(status, 1, label)
            self.assertIn("[privacy]", output, label)
            self.assertNotIn(sample, output, label)

    def test_reserved_field_names(self):
        for key in ("hostname", "Host_Name", "user", "username", "ip_address", "mac", "serial-number", "machine_id",
                    "uuid", "email", "env", "cwd", "model_path"):
            document = examples.base_document()
            document["hardware"][key] = "x"
            _, findings = check(document)
            messages = [f.message for f in findings if f.code == "privacy"]
            self.assertIn("field name is reserved for identifying data", messages, key)

    def test_invisible_characters_are_rejected(self):
        for character in ("\u200b", "\u202e", "\x00", "\x1b", "\n"):
            document = examples.base_document()
            document["notes"] = "fast" + character + "run"
            codes, _ = check(document)
            self.assertIn("privacy", codes, repr(character))

    def test_harmless_values_are_not_flagged(self):
        harmless = {
            "windows build number": join("10", "0", "26100", "4652"),
            "driver version": join("25", "3", "1"),
            "kernel release": "6.17.4-200.fc43.x86_64",
            "cpu name": "Example Chip 9000 w/ Graphics 900 (16C/32T)",
            "sha256": examples.fake_sha256("anything"),
            "four part version": join("1", "2", "3", "4"),
        }
        for label, sample in harmless.items():
            findings = validate.scan_private({"value": sample})
            self.assertEqual(findings, [], label)
        for build in examples.VALID.values():
            self.assertEqual(validate.scan_private(build()), [])


class Format02(unittest.TestCase):
    """What format 0.2 added: accuracy status and paths, approximation switches, hash kind, throttling."""

    def test_format_0_1_stays_as_a_file_but_is_refused(self):
        old_schema = os.path.join(TOOLS, "..", "schema", "result-0.1.schema.json")
        self.assertTrue(os.path.isfile(old_schema))
        self.assertEqual(validate.SCHEMA_VERSION, "0.4")
        document = examples.base_document()
        document["schema_version"] = "0.1"
        codes, findings = check(document)
        self.assertEqual(codes, {"schema"})
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].pointer, "/schema_version")
        self.assertIn("no longer accepted", findings[0].message)
        # A file that really has the shape of 0.1 gets the same single message.
        with open(old_schema, "rb") as handle:
            self.assertEqual(json.loads(handle.read().decode("utf-8"))["properties"]["schema_version"]["const"], "0.1")

    def test_not_measured_accuracy_is_valid_but_never_confirmed(self):
        document = examples.not_measured_document()
        self.assertEqual(document["accuracy"], {"status": "not-measured"})
        self.assertEqual(check(document)[0], set())
        self.assertEqual(check(document, submission=True)[0], set())
        document["submission"]["state"] = "reproduced-1"
        self.assertEqual(check(document)[0], set())
        document["submission"]["state"] = "confirmed"
        codes, findings = check(document)
        self.assertEqual(codes, {"state"})
        self.assertIn("without measured accuracy", findings[0].message)
        for state in ("disputed", "withdrawn"):
            document["submission"]["state"] = state
            self.assertEqual(check(document)[0], set(), state)

    def test_measured_accuracy_needs_reference_and_both_paths(self):
        for name in validate.ACCURACY_MEASURED_FIELDS:
            document = examples.base_document()
            del document["accuracy"][name]
            codes, findings = check(document)
            self.assertEqual(codes, {"plausibility"}, name)
            self.assertEqual(findings[0].pointer, "/accuracy/" + name)
        document = examples.base_document()
        del document["accuracy"]["status"]
        self.assertEqual(check(document)[0], {"schema"})
        for path in ("prefill", "decode"):
            for field in ("positions", "kld_mean", "top1_agreement_pct"):
                document = examples.base_document()
                del document["accuracy"][path][field]
                self.assertEqual(check(document)[0], {"schema"}, path + "/" + field)
            document = examples.base_document()
            document["accuracy"][path]["draft"] = True
            self.assertEqual(check(document)[0], {"schema"}, path)

    def test_not_measured_accuracy_carries_nothing_else(self):
        for name in validate.ACCURACY_MEASURED_FIELDS:
            document = examples.base_document()
            document["accuracy"] = {"status": "not-measured", name: examples.base_document()["accuracy"][name]}
            self.assertEqual(check(document)[0], {"plausibility"}, name)

    def test_approximations_are_empty_exactly_for_tier_exact(self):
        self.assertEqual(check(examples.exact_document())[0], set())
        self.assertEqual(examples.exact_document()["settings"]["approximations"], [])
        fast = examples.base_document()
        self.assertGreaterEqual(len(fast["settings"]["approximations"]), 4)
        fast["settings"]["approximations"] = []
        examples.finalise(fast)
        self.assertEqual(check(fast)[0], {"plausibility"})
        exact = examples.exact_document()
        exact["settings"]["approximations"] = [{"name": "draft-experts", "kind": "skipped-experts", "value": "6"}]
        exact["settings"]["computes_full_model"] = False
        examples.finalise(exact)
        self.assertEqual(check(exact)[0], {"plausibility"})

    def test_approximation_entries_are_name_and_value(self):
        for entry in (
            {"name": "draft-experts", "kind": "skipped-experts"},
            {"kind": "skipped-experts", "value": "6"},
            {"name": "draft-experts", "kind": "skipped-experts", "value": 6},
            {"name": "Draft Experts", "kind": "skipped-experts", "value": "6"},
            {"name": "draft-experts", "kind": "skipped-experts", "value": ""},
            {"name": "draft-experts", "kind": "skipped-experts", "value": "<b>6</b>"},
            {"name": "draft-experts", "kind": "skipped-experts", "value": "6", "note": "x"},
            "draft-experts=6",
        ):
            document = examples.base_document()
            document["settings"]["approximations"] = [entry]
            self.assertIn("schema", check(document)[0], repr(entry))

    def test_result_id_depends_on_the_approximations_and_the_hash_kind(self):
        document = examples.base_document()
        other = copy.deepcopy(document)
        other["settings"]["approximations"][1]["value"] = "8 of 10"
        self.assertNotEqual(validate.result_id_for(document), validate.result_id_for(other))
        other = copy.deepcopy(document)
        other["determinism"]["kind"] = "text"
        self.assertNotEqual(validate.result_id_for(document), validate.result_id_for(other))

    def test_determinism_by_text_has_no_token_ids(self):
        document = examples.not_measured_document()
        self.assertEqual(document["determinism"]["kind"], "text")
        self.assertNotIn("token_ids", document["determinism"])
        self.assertEqual(check(document)[0], set())
        document["determinism"]["token_ids"] = examples.base_document()["determinism"]["token_ids"]
        self.assertEqual(check(document)[0], {"plausibility"})
        document = examples.base_document()
        document["determinism"]["kind"] = "bytes"
        self.assertEqual(check(document)[0], {"schema"})

    def test_throttled_has_three_values(self):
        for value, valid in ((True, True), (False, True), ("unknown", True), ("no", False), (None, False),
                             (0, False), ("true", False)):
            document = examples.base_document()
            document["conditions"]["throttled"] = value
            self.assertEqual(check(document)[0], set() if valid else {"schema"}, repr(value))
        # Throttled blocks a reproduction state; unknown and false do not.
        for value, codes in ((True, {"state"}), (False, set()), ("unknown", set())):
            for state in ("reproduced-1", "confirmed"):
                document = examples.base_document()
                document["conditions"]["throttled"] = value
                document["submission"]["state"] = state
                self.assertEqual(check(document)[0], codes, "%r %s" % (value, state))


class Format03(unittest.TestCase):
    """What format 0.3 added: task language per scenario (ranking in English only), draft
    statistics, marks and sampling preset, compute path, device profile; 0.2 stays readable."""

    def test_every_scenario_names_its_language(self):
        schema = load_schema()
        item = schema["properties"]["scenarios"]["items"]
        self.assertIn("language", item["required"])
        self.assertEqual(validate.RANKED_LANGUAGE, "en")
        for value, valid in (("en", True), ("de", True), ("fr", True), ("EN", False), ("eng", False),
                             ("english", False), ("", False), (1, False), (None, False)):
            document = examples.base_document()
            document["scenarios"][0]["language"] = value
            codes, _ = check(document)
            if valid and value != "en":
                # decode-short then lacks its English series, or appears twice in German.
                self.assertEqual(codes, {"plausibility"}, repr(value))
            else:
                self.assertEqual(codes, set() if valid else {"schema"}, repr(value))

    def test_a_file_without_english_main_series_is_refused(self):
        codes, findings = check(examples.invalid_document("no-english-series"))
        self.assertEqual(codes, {"plausibility"})
        messages = [finding.message for finding in findings]
        for name in validate.REQUIRED_SCENARIOS:
            self.assertIn("mandatory scenario %s has no English series" % name, messages)
        # A German series does not stand in for a missing English one.
        codes, findings = check(examples.invalid_document("mandatory-scenario-only-in-german"))
        self.assertEqual([f.message for f in findings], ["mandatory scenario decode-long has no English series"])

    def test_additional_languages_are_optional_and_may_be_partial(self):
        document = examples.base_document()
        languages = {item["language"] for item in document["scenarios"]}
        self.assertEqual(languages, {"en", "de"})
        self.assertEqual(check(document)[0], set())
        # German only for one scenario: fine.
        document["scenarios"] = [item for item in document["scenarios"]
                                 if item["language"] == "en" or item["id"] == "decode-long"]
        self.assertEqual(check(document)[0], set())
        # The same scenario twice in one language is not.
        document["scenarios"].append(copy.deepcopy(document["scenarios"][-1]))
        self.assertEqual(check(document)[0], {"plausibility"})

    def test_noise_in_an_additional_language_does_not_block_confirmation(self):
        document = examples.base_document()
        document["submission"]["state"] = "confirmed"
        for item in document["scenarios"]:
            if item["language"] == "de" and item["id"] == "decode-short":
                item["runs"] = [10.0, 12.0, 8.0, 11.0, 9.0]
        examples.finalise(document)
        self.assertEqual(check(document)[0], set())
        document["scenarios"][0]["runs"] = [10.0, 12.0, 8.0, 11.0, 9.0]
        examples.finalise(document)
        self.assertEqual(check(document)[0], {"state"})

    def test_draft_statistics(self):
        document = examples.base_document()
        self.assertEqual(set(document["scenarios"][0]["draft"]), {"tokens_per_pass", "acceptance_pct", "pass_ms"})
        for draft, codes in (
            ({"tokens_per_pass": 1.0}, set()),
            ({"acceptance_pct": 0}, set()),
            ({"pass_ms": 12.5}, set()),
            ({}, {"plausibility"}),
            ({"tokens_per_pass": 0.9}, {"schema"}),
            ({"tokens_per_pass": 65}, {"schema"}),
            ({"acceptance_pct": 100.5}, {"schema"}),
            ({"pass_ms": -1}, {"schema"}),
            ({"accepted": 3}, {"schema"}),
            ({"tokens_per_pass": "2"}, {"schema"}),
        ):
            document = examples.base_document()
            document["scenarios"][0]["draft"] = draft
            self.assertEqual(check(document)[0], codes, repr(draft))
        for index, codes in ((2, {"plausibility"}), (4, {"plausibility"}), (5, {"plausibility"}), (1, set())):
            document = examples.base_document()
            document["scenarios"][index]["draft"] = {"tokens_per_pass": 1.5}
            self.assertEqual(check(document)[0], codes, document["scenarios"][index]["id"])

    def test_marks_and_sampling_preset(self):
        document = examples.base_document()
        self.assertEqual(document["scenarios"][2]["marks"], ["token-not-visible"])
        for marks, codes in ((["token-not-visible"], set()), ([], set()), (["token-not-visible"] * 2, {"schema"}),
                             (["noisy"], {"schema"}), ("token-not-visible", {"schema"})):
            document = examples.base_document()
            document["scenarios"][2]["marks"] = marks
            self.assertEqual(check(document)[0], codes, repr(marks))
        for preset, codes in (("vendor", set()), ("greedy", set()), ("Vendor Preset", {"schema"}), ("", {"schema"})):
            document = examples.base_document()
            document["scenarios"][0]["sampling_preset"] = preset
            self.assertEqual(check(document)[0], codes, repr(preset))

    def test_compute_path_is_free_but_plain(self):
        for value, codes in (("gen3", set()), ("vk-gen2+fp16:mma", set()), ("G2.1_x", set()),
                             ("gen 3", {"schema"}), ("-gen", {"schema"}), ("x" * 65, {"schema"})):
            document = examples.base_document()
            document["engine"]["compute_path"] = value
            examples.finalise(document)
            self.assertEqual(check(document)[0], codes, value)
        # It is descriptive and does not enter the identifier.
        document = examples.base_document()
        other = copy.deepcopy(document)
        other["engine"]["compute_path"] = "gen9"
        self.assertEqual(validate.result_id_for(document), validate.result_id_for(other))

    def test_device_profile(self):
        document = examples.base_document()
        del document["device_profile"]
        self.assertEqual(check(document)[0], set())
        for change, codes in (
            (lambda p: p.pop("power_limit_w"), set()),
            (lambda p: p.pop("driver"), set()),
            (lambda p: p.pop("memory_read_method"), set()),
            (lambda p: p.pop("memory_read_gb_s"), {"schema"}),
            (lambda p: p.update(memory_read_gb_s=0), {"schema"}),
            (lambda p: p.update(memory_read_gb_s="256"), {"schema"}),
            (lambda p: p.update(hostname="x"), {"schema", "privacy"}),
            (lambda p: p["driver"].update(version="see " + "/" + "home" + "/someone"), {"privacy"}),
        ):
            document = examples.base_document()
            change(document["device_profile"])
            self.assertEqual(check(document)[0], codes)

    def test_format_0_2_stays_readable_but_is_not_accepted_as_new(self):
        document = examples.legacy_format_0_2_document()
        self.assertEqual(document["schema_version"], "0.2")
        self.assertNotIn("language", document["scenarios"][0])
        self.assertEqual(check(document)[0], set())
        codes, findings = check(document, submission=True)
        self.assertEqual(codes, {"schema"})
        self.assertIn("must use format 0.4", findings[0].message)
        # Fields of 0.3 are unknown to 0.2, and 0.3 needs the language.
        with_language = copy.deepcopy(document)
        with_language["scenarios"][0]["language"] = "en"
        self.assertEqual(check(with_language)[0], {"schema"})
        as_new = copy.deepcopy(document)
        as_new["schema_version"] = "0.3"
        examples.finalise(as_new)
        self.assertEqual(check(as_new)[0], {"schema"})
        # The mandatory scenarios of 0.2 count as the ranked series.
        missing = copy.deepcopy(document)
        missing["scenarios"] = missing["scenarios"][1:]
        _, findings = check(missing)
        self.assertEqual([f.message for f in findings], ["mandatory scenario decode-short is missing"])

    def test_unknown_format_version_gets_a_schema_finding(self):
        document = examples.base_document()
        document["schema_version"] = "0.9"
        self.assertEqual(check(document)[0], {"schema"})


class Format04(unittest.TestCase):
    """What format 0.4 added: origin of the tokens, reasoning and answer apart, cold and reused
    prompt tokens apart, several users, and the conditions a speed must be stated with."""

    def change(self, mutate, codes, note=None):
        document = examples.base_document()
        mutate(document)
        if "schema" not in codes:  # the identifier needs every field
            examples.finalise(document)
        got, findings = check(document)
        self.assertEqual(got, codes, note or findings)

    def scenario(self, document, name):
        return next(item for item in document["scenarios"] if item["id"] == name)

    def test_origin_is_mandatory_and_adds_up(self):
        def put(value):
            return lambda d: d["scenarios"][0].update(origin=value)
        whole = {"generated": 640, "mtp": 250, "lookup": 40, "normal": 350}
        self.change(put(whole), set())
        self.change(put("not-reported"), set())
        self.change(put(dict(whole, normal=351)), {"stats"})
        self.change(put({"generated": 640, "mtp": 250, "lookup": 40}), {"schema"})
        self.change(put(dict(whole, lookup="not-reported")), {"schema"})
        self.change(put("unknown"), {"schema"})
        self.change(put(0), {"schema"})
        self.change(lambda d: d["scenarios"][0].pop("origin"), {"plausibility"})
        self.change(lambda d: d["scenarios"][2].update(origin=whole), {"plausibility"})

    def test_reasoning_and_answer_are_apart(self):
        def put(value):
            return lambda d: d["scenarios"][0].update(writing=value)
        self.change(put({"reasoning": {"tokens": 200, "tok_s": 9.0}, "answer": {"tokens": 440}}), set())
        self.change(put("not-reported"), set())
        # Together they are all generated tokens.
        self.change(put({"reasoning": {"tokens": 200}, "answer": {"tokens": 441}}), {"stats"})
        self.change(put({"answer": {"tokens": 640}}), {"schema"})
        self.change(lambda d: d["scenarios"][0].pop("writing"), {"plausibility"})

    def test_reused_prompt_tokens_are_apart_and_few_in_a_cold_scenario(self):
        def put(value):
            return lambda d: d["scenarios"][2].update(reading=value)
        self.change(put({"prompt": 2560, "cold": 2550, "reused": 10, "effective_tok_s": 100.6}), set())
        self.change(put("not-reported"), set())
        self.change(put({"prompt": 2560, "cold": 2560, "reused": 10, "effective_tok_s": 100.6}), {"stats"})
        # More than 5 % reused: that was not a cold run.
        self.change(put({"prompt": 2560, "cold": 2400, "reused": 160, "effective_tok_s": 107.0}), {"plausibility"})
        # The effective rate counts more tokens over the same time, it can not be lower.
        self.change(put({"prompt": 2560, "cold": 2550, "reused": 10, "effective_tok_s": 90.0}), {"stats"})
        self.change(lambda d: d["scenarios"][2].pop("reading"), {"plausibility"})

    def test_several_users(self):
        def put(**values):
            return lambda d: self.scenario(d, "parallel-2-total").update(**values)
        window = [2.0, 2.1, 2.0, 1.9, 2.0]
        self.change(put(users={"count": 2, "all_writing_s": window}), set())
        self.change(put(users={"count": 4, "all_writing_s": window}), {"plausibility"})
        self.change(put(users={"count": 2, "all_writing_s": window + [2.0]}), {"stats"})
        self.change(lambda d: self.scenario(d, "parallel-2-total").pop("users"), {"plausibility"})
        # Users that did not write at the same time, or hardly: the file has to say so.
        short = {"count": 2, "all_writing_s": [0.4, 2.0, 2.0, 2.0, 2.0]}
        self.change(put(users=short), {"plausibility"})
        self.change(put(users=short, marks=["short-window"]), set())
        never = {"count": 2, "all_writing_s": [0, 0, 0, 0, 0]}
        self.change(put(users=never, marks=["not-simultaneous"]), set())
        # The slowest user is not faster than the median user.
        self.change(lambda d: self.scenario(d, "parallel-2-slowest").update(runs=[90.0] * 5), {"stats"})

    def test_two_four_and_eight_users_are_part_of_the_format(self):
        for users in (2, 4, 8, 16):
            for suffix, unit in (("total", "tok/s"), ("writing", "tok/s"), ("stream", "tok/s"),
                                 ("slowest", "tok/s"), ("ttft-p95", "ms")):
                self.assertEqual(validate.UNIT_BY_SCENARIO["parallel-%d-%s" % (users, suffix)], unit)

    def test_power_limit_is_stated(self):
        def put(value):
            return lambda d: d["conditions"].update(power_limit_w=value)
        self.change(lambda d: d["conditions"].pop("power_limit_w"), {"schema"})
        self.change(put("unknown"), {"plausibility"})  # the device profile says 120
        self.change(put(90), {"plausibility"})
        self.change(put(0), {"schema"})
        self.change(put("120 W"), {"schema"})

        def unknown(document):
            document["conditions"]["power_limit_w"] = "unknown"
            del document["device_profile"]["power_limit_w"]
        self.change(unknown, set())

        def confirmed(document):
            unknown(document)
            document["submission"]["state"] = "confirmed"
        self.change(confirmed, {"state"})

    def test_rounding_class_and_lookup_are_stated(self):
        self.change(lambda d: d["settings"].pop("rounding_class"), {"schema"})
        self.change(lambda d: d["settings"].pop("context_lookup"), {"schema"})
        for value, codes in (("on", set()), ("not-reported", set()), ("maybe", {"schema"})):
            self.change(lambda d, v=value: d["settings"].update(context_lookup=v), codes, value)
        # Lookup off and tokens from lookup contradict each other.
        self.change(lambda d: d["settings"].update(context_lookup="off"), {"plausibility"})

        def without(document):
            document["settings"]["context_lookup"] = "off"
            for item in document["scenarios"]:
                if "origin" in item:
                    item["origin"]["normal"] += item["origin"]["lookup"]
                    item["origin"]["lookup"] = 0
        self.change(without, set())

    def test_left_out_experts_have_a_field_of_their_own(self):
        def put(kind, full):
            def mutate(document):
                document["settings"]["approximations"][1]["kind"] = kind
                document["settings"]["computes_full_model"] = full
            return mutate
        self.change(put("skipped-experts", False), set())
        self.change(put("skipped-experts", True), {"plausibility"})
        self.change(put("skipped-layers", False), set())
        self.change(put("number-format", True), set())
        self.change(put("number-format", False), {"plausibility"})
        self.change(put("unknown", "unknown"), set())
        self.change(put("unknown", True), {"plausibility"})
        self.change(put("faster", True), {"schema"})
        self.change(lambda d: d["settings"].pop("computes_full_model"), {"schema"})
        self.change(lambda d: d["settings"]["approximations"][0].pop("kind"), {"schema"})

    def test_the_first_suite_can_not_fill_this_format(self):
        self.change(lambda d: d["tool"].update(suite_version="0.1"), {"plausibility"})

    def test_a_rate_over_less_than_a_second_is_never_confirmed(self):
        def mutate(document):
            document["submission"]["state"] = "confirmed"
            document["scenarios"][0]["marks"] = ["short-window"]
        self.change(mutate, {"state"})

    def test_result_id_tells_sessions_with_other_conditions_apart(self):
        document = examples.base_document()
        for group, name, value in (("settings", "context_lookup", "off"), ("settings", "rounding_class", "other"),
                                   ("conditions", "power_limit_w", 90)):
            other = copy.deepcopy(document)
            other[group][name] = value
            self.assertNotEqual(validate.result_id_for(document), validate.result_id_for(other), name)

    def test_format_0_3_stays_readable_but_is_not_accepted_as_new(self):
        document = examples.legacy_format_0_3_document()
        self.assertEqual(document["schema_version"], "0.3")
        self.assertEqual(check(document)[0], set())
        codes, findings = check(document, submission=True)
        self.assertEqual(codes, {"schema"})
        self.assertIn("must use format 0.4", findings[0].message)
        # The identifier of an old file does not change.
        self.assertEqual(document["result_id"], "55552593bab5")


class SubmissionRules(unittest.TestCase):
    def test_state_must_be_submitted(self):
        for state in ("reproduced-1", "confirmed", "disputed", "withdrawn"):
            document = examples.base_document()
            document["submission"]["state"] = state
            self.assertEqual(check(document, submission=True)[0], {"state"}, state)
            self.assertEqual(check(document)[0], set(), state)

    def test_submitter_must_match(self):
        document = examples.base_document()
        self.assertEqual(check(document, submission=True, expect_submitter="Example-User")[0], set())
        self.assertEqual(check(document, submission=True, expect_submitter="someone-else")[0], {"submitter"})

    def test_old_sessions_are_not_accepted_as_new(self):
        document = examples.base_document()
        late = NOW + datetime.timedelta(days=40)
        data = json.dumps(document).encode("utf-8")
        _, findings = validate.validate_bytes(data, new_validator(), late, submission=True)
        self.assertEqual({f.code for f in findings}, {"plausibility"})

    def test_cli_rejects_strange_submitter_argument(self):
        path = os.path.join(examples.EXAMPLES_DIR, "valid", "moe-fast.json")
        status, _ = run_cli("--submission", "--expect-submitter", "a b; rm", path)
        self.assertEqual(status, 2)
        status, _ = run_cli("--expect-submitter", "example-user", path)
        self.assertEqual(status, 2)

    def test_cli_needs_exactly_one_mode(self):
        self.assertEqual(run_cli()[0], 2)
        self.assertEqual(run_cli("--all", "x.json")[0], 2)


class SafeOutput(unittest.TestCase):
    def test_log_commands_and_line_breaks_are_neutralised(self):
        hostile = "x\n::error::pwned\r\x1b[31m`$(id)`<script>"
        cleaned = validate.safe_text(hostile)
        for forbidden in ("\n", "\r", "\x1b", "`", "$", "<", ">"):
            self.assertNotIn(forbidden, cleaned)
        self.assertLessEqual(len(validate.safe_text("a" * 1000)), 163)

    def test_unknown_field_name_is_not_echoed(self):
        document = examples.base_document()
        document["zzz-secret-field-name"] = 1
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "x.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(document, handle)
            status, output = run_cli("--now", NOW_TEXT, path)
        self.assertEqual(status, 1)
        self.assertNotIn("zzz-secret-field-name", output)


def git(repo, *arguments, **options):
    environment = dict(os.environ)
    environment.update(
        {
            "GIT_AUTHOR_NAME": "test",
            "GIT_AUTHOR_EMAIL": "test@example.invalid",
            "GIT_COMMITTER_NAME": "test",
            "GIT_COMMITTER_EMAIL": "test@example.invalid",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        }
    )
    when = options.get("when")
    if when is not None:
        stamp = "%d +0000" % int(when.timestamp())
        environment.update({"GIT_AUTHOR_DATE": stamp, "GIT_COMMITTER_DATE": stamp})
    done = subprocess.run(
        ["git", "-C", repo, "-c", "commit.gpgsign=false", "-c", "core.hooksPath=" + os.devnull] + list(arguments),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
        check=True,
    )
    return done.stdout.decode("utf-8").strip()


@unittest.skipUnless(HAVE_GIT, "git is not installed")
class TreeAndDiff(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.repo = os.path.join(self._directory.name, "repo")
        os.makedirs(os.path.join(self.repo, "leaderboard", "results"))
        git(self.repo, "init", "--quiet", "--initial-branch=main")
        self.write("leaderboard/results/.gitkeep", "")
        self.write("README.md", "test\n")
        self.commit("initial")

    def tearDown(self):
        self._directory.cleanup()

    def write(self, relative, content):
        target = os.path.join(self.repo, *relative.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)

    def commit(self, message, when=None):
        git(self.repo, "add", "--all")
        git(self.repo, "commit", "--quiet", "--allow-empty", "-m", message, when=when)
        return git(self.repo, "rev-parse", "HEAD")

    def add_result(self, document, relative=None):
        relative = relative or validate.expected_relative_path(document)
        self.write(relative, examples.to_text(document))
        return relative

    def cli(self, *arguments):
        return run_cli("--repo", self.repo, "--now", NOW_TEXT, *arguments)

    def test_all_on_empty_tree(self):
        status, output = self.cli("--all")
        self.assertEqual(status, 0, output)
        self.assertIn("checked 0, failed 0", output)

    def test_all_accepts_well_placed_files_and_rejects_others(self):
        self.add_result(examples.base_document())
        self.add_result(examples.exact_document())
        status, output = self.cli("--all")
        self.assertEqual(status, 0, output)
        self.assertIn("checked 2, failed 0", output)

        self.add_result(examples.minimal_other_engine_document(), "leaderboard/results/misplaced.json")
        self.write("leaderboard/results/example-chip-64g/readme.txt", "hello\n")
        status, output = self.cli("--all")
        self.assertEqual(status, 1, output)
        self.assertIn("checked 4, failed 2", output)
        self.assertIn("[path]", output)
        self.assertIn("[file]", output)

    def test_all_detects_duplicate_identifiers(self):
        document = examples.base_document()
        self.add_result(document)
        self.add_result(document, "leaderboard/results/copy/example-model/moe/20261220-%s.json" % document["result_id"])
        status, output = self.cli("--all")
        self.assertEqual(status, 1, output)
        self.assertIn("identifier is used by another file", output)

    def test_diff_accepts_a_clean_submission(self):
        self.add_result(examples.base_document())
        self.commit("data: add result")
        status, output = self.cli("--diff", "HEAD^1", "--submission", "--expect-submitter", "example-user")
        self.assertEqual(status, 0, output)
        self.assertIn("checked 1, failed 0", output)

    def test_diff_without_result_changes_is_fine(self):
        self.write("README.md", "changed\n")
        self.commit("docs: change readme")
        status, output = self.cli("--diff", "HEAD^1", "--submission")
        self.assertEqual(status, 0, output)
        self.assertIn("no changes under leaderboard/results", output)

    def test_diff_rejects_wrong_submitter_and_self_confirmation(self):
        document = examples.base_document()
        document["submission"]["state"] = "confirmed"
        self.add_result(document)
        self.commit("data: add result")
        status, output = self.cli("--diff", "HEAD^1", "--submission", "--expect-submitter", "someone-else")
        self.assertEqual(status, 1, output)
        self.assertIn("[state]", output)
        self.assertIn("[submitter]", output)

    def test_diff_rejects_mixed_pull_requests(self):
        self.add_result(examples.base_document())
        self.write(".github/workflows/leaderboard-check.yml", "name: changed\n")
        self.commit("data: add result and change the check")
        status, output = self.cli("--diff", "HEAD^1", "--submission")
        self.assertEqual(status, 1, output)
        self.assertIn("[diff]", output)
        self.assertIn("1 other file(s) changed", output)

    def test_diff_rejects_non_json_and_misplaced_files(self):
        self.write("leaderboard/results/example-chip-64g/run.sh", "#!/bin/sh\necho hi\n")
        self.add_result(examples.base_document(), "leaderboard/results/wrong/place.json")
        self.commit("data: odd files")
        status, output = self.cli("--diff", "HEAD^1", "--submission")
        self.assertEqual(status, 1, output)
        self.assertIn("checked 2, failed 2", output)

    def test_diff_protects_merged_files(self):
        document = examples.base_document()
        relative = self.add_result(document)
        self.commit("data: add result")

        # A submitter may not touch an existing file at all.
        changed = copy.deepcopy(document)
        changed["submission"]["state"] = "confirmed"
        self.write(relative, examples.to_text(changed))
        self.commit("data: confirm")
        status, output = self.cli("--diff", "HEAD^1", "--submission")
        self.assertEqual(status, 1, output)
        self.assertIn("may not change an existing result file", output)

        # A maintainer may change the state and nothing else.
        status, output = self.cli("--diff", "HEAD^1")
        self.assertEqual(status, 0, output)

        tampered = copy.deepcopy(changed)
        tampered["scenarios"][0]["runs"] = [20.1, 20.3, 20.2, 20.0, 20.2]
        examples.finalise(tampered)
        tampered["result_id"] = changed["result_id"]
        self.write(relative, examples.to_text(tampered))
        self.commit("data: tamper")
        status, output = self.cli("--diff", "HEAD^1")
        self.assertEqual(status, 1, output)
        self.assertIn("immutable except for submission.state", output)

        os.remove(os.path.join(self.repo, *relative.split("/")))
        self.commit("data: delete")
        status, output = self.cli("--diff", "HEAD^1")
        self.assertEqual(status, 1, output)
        self.assertIn("never deleted", output)

    def test_diff_rejects_symlinks(self):
        document = examples.base_document()
        relative = validate.expected_relative_path(document)
        target = os.path.join(self.repo, *relative.split("/"))
        os.makedirs(os.path.dirname(target))
        try:
            os.symlink(os.path.join(self.repo, "README.md"), target)
        except OSError:
            self.skipTest("symbolic links are not available")
        self.commit("data: link")
        status, output = self.cli("--diff", "HEAD^1", "--submission")
        self.assertEqual(status, 1, output)
        self.assertIn("symbolic links are not accepted", output)

    def test_diff_argument_is_validated(self):
        for hostile in ("--output=x", "main; id", "HEAD@{1}", "-p"):
            status, _ = self.cli("--diff", hostile) if not hostile.startswith("-") else self.cli("--diff=" + hostile)
            self.assertEqual(status, 2, hostile)

    def test_challenge(self):
        old = self.commit("old commit", when=NOW - datetime.timedelta(days=18))
        fresh = self.commit("fresh commit", when=NOW - datetime.timedelta(days=2))
        git(self.repo, "checkout", "--quiet", "-b", "side")
        side = self.commit("not on main", when=NOW - datetime.timedelta(days=1))
        git(self.repo, "checkout", "--quiet", "main")

        def codes_for(challenge, created="2026-12-20T10:00:00Z", submission=True):
            document = examples.base_document()
            document["challenge"]["value"] = challenge
            document["created_utc"] = created
            examples.finalise(document)
            return check(document, submission=submission, challenge_repo=self.repo)[0]

        self.assertEqual(codes_for(fresh), set())
        self.assertEqual(codes_for(old), {"challenge"})
        self.assertEqual(codes_for(side), {"challenge"})
        self.assertEqual(codes_for(examples.fake_gitsha("unknown")), {"challenge"})
        # The session can not be older than its challenge.
        self.assertEqual(codes_for(fresh, created="2026-12-18T10:00:00Z"), {"challenge"})
        # A file that is already on main: the challenge only has to have been recent when
        # the session ran. Submitting the same file today would be too late.
        self.assertEqual(codes_for(old, created="2026-12-04T10:00:00Z", submission=False), set())
        self.assertEqual(codes_for(old, created="2026-12-04T10:00:00Z", submission=True), {"challenge"})


if __name__ == "__main__":
    unittest.main()

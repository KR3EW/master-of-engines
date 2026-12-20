"""Tests for validate_formats.py: model cards and device profiles.

Run from the repository root:

    python3 -m unittest discover -s leaderboard/tools/tests -t leaderboard/tools

Strings that look like private data are put together at run time, so that this file
itself contains none of them.
"""

import contextlib
import copy
import datetime
import io
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
REPO = os.path.normpath(os.path.join(TOOLS, "..", ".."))
for entry in (TOOLS, HERE):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import examples  # noqa: E402
import validate  # noqa: E402
import validate_formats  # noqa: E402

NOW = datetime.datetime(2026, 12, 21, 12, 0, 0, tzinfo=datetime.timezone.utc)
SCHEMA_DIR = os.path.join(TOOLS, "..", "schema")
NANO_CARD = os.path.join(REPO, "leaderboard", "models", "mistral5-nano.json")
DEVICE_EXAMPLE = os.path.join(REPO, "docs", "formats", "examples", "example-device-profile.json")


def load(path):
    with open(path, "rb") as handle:
        return json.loads(handle.read().decode("utf-8"))


def check(document, relative_path=None):
    validators = validate_formats.load_format_validators(SCHEMA_DIR)
    data = json.dumps(document).encode("utf-8")
    _, _, findings = validate_formats.validate_format_bytes(data, validators, NOW, relative_path=relative_path)
    return {finding.code for finding in findings}, findings


class Schemas(unittest.TestCase):
    def test_schemas_use_the_supported_subset_and_close_every_object(self):
        for name in validate_formats.FORMATS.values():
            schema = load(os.path.join(SCHEMA_DIR, name))
            validate.SchemaValidator(schema)

            def walk(node, where):
                if isinstance(node, dict):
                    if node.get("type") == "object" or node.get("type") == ["object", "null"]:
                        self.assertIs(node.get("additionalProperties"), False, where)
                    for key, value in node.items():
                        walk(value, where + "/" + key)
                elif isinstance(node, list):
                    for index, value in enumerate(node):
                        walk(value, "%s/%d" % (where, index))

            walk(schema, name)

    def test_agrees_with_the_jsonschema_package_if_installed(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is not installed (optional cross-check)")
        for name, document in (("model-card-0.1.schema.json", load(NANO_CARD)),
                               ("device-profile-0.1.schema.json", load(DEVICE_EXAMPLE))):
            schema = load(os.path.join(SCHEMA_DIR, name))
            jsonschema.Draft202012Validator.check_schema(schema)
            self.assertTrue(jsonschema.Draft202012Validator(schema).is_valid(document), name)


class ModelCard(unittest.TestCase):
    def test_the_published_card_is_valid(self):
        card = load(NANO_CARD)
        self.assertEqual(check(card, "leaderboard/models/mistral5-nano.json")[0], set())
        # Facts it carries: identity, files with checksums, structure, formats, language.
        self.assertEqual(card["source"]["repo"], "mistralai/NemoChonk-Nano-95B-A7B-Preview")
        weights = [item for item in card["files"] if item["role"] == "weights"]
        self.assertEqual(len(weights), 4)
        self.assertTrue(all(item["sha256"] and item["bytes"] for item in weights))
        blocks = card["architecture"]["blocks"]
        self.assertEqual(blocks[0]["block"], "embedding")
        self.assertEqual(blocks[-2]["block"], "output-head")
        counted = {}
        for block in blocks:
            counted[block["block"]] = counted.get(block["block"], 0) + block["count"]
        # The publisher's pattern has 72 symbols, one per sublayer: 32 GDP mixers, 8 sparse
        # attentions, 4 dense feed-forward parts, 28 mixtures of experts.
        self.assertEqual(sum(counted[name] for name in ("gdp-mixer", "sparse-attention", "dense-ffn", "moe-ffn")), 72)
        self.assertEqual(counted["gdp-mixer"], 32)
        self.assertEqual(counted["moe-ffn"], 28)
        self.assertEqual(counted["sparse-attention"], 8)
        self.assertEqual(counted["dense-ffn"], 4)
        self.assertEqual(len(card["architecture"]["layer_pattern"]), 72)
        # Room for the measured deviation of every recipe, empty until measured.
        self.assertTrue(all(recipe["deviation"] is None for recipe in card["recipes"]))

    def test_the_synthetic_card_is_valid(self):
        self.assertEqual(check(examples.example_model_card())[0], set())

    def test_consistency_rules(self):
        cases = []

        def case(label, change, codes):
            cases.append((label, change, codes))

        case("duplicate file", lambda c: c["files"].append(copy.deepcopy(c["files"][0])), {"plausibility"})
        case("no weights", lambda c: [f.update(role="other") for f in c["files"] if f["role"] == "weights"],
             {"plausibility"})
        case("tokenizer not listed", lambda c: c["language"]["tokenizer"].update(file="missing.json"), {"plausibility"})
        case("license not listed", lambda c: c["license"].update(file="COPYING"), {"plausibility"})
        case("default level unknown", lambda c: c["language"].update(default_reasoning="ultra"), {"plausibility"})
        case("template file with engine", lambda c: c["language"]["chat_template"].update(file="tokenizer.json"),
             {"plausibility"})
        case("more active than total", lambda c: c["parameters"].update(active_per_token=3000000000), {"plausibility"})
        case("blocks not merged", lambda c: c["architecture"]["blocks"].insert(1, {"block": "embedding", "count": 2}),
             {"plausibility"})
        case("bytes beyond files", lambda c: c["bytes_per_token"].update(value=10 ** 12), {"plausibility"})
        case("duplicate recipe", lambda c: c["recipes"].append(copy.deepcopy(c["recipes"][0])), {"plausibility"})
        case("duplicate role", lambda c: c["formats_as_published"].append(copy.deepcopy(c["formats_as_published"][0])),
             {"plausibility"})
        case("unknown field", lambda c: c.update(weights_url="x"), {"schema"})
        case("unknown role", lambda c: c["files"][0].update(role="model"), {"schema"})
        case("file in a directory", lambda c: c["files"][0].update(name="models/a.safetensors"), {"schema"})
        case("bad hash", lambda c: c["files"][0].update(sha256="ABC"), {"schema"})
        case("deviation without paths", lambda c: c["recipes"][1].update(deviation={"reference_id": "r"}), {"schema"})
        case("quotes in notes", lambda c: c.update(notes='say "fast"'), {"schema"})
        for label, change, codes in cases:
            card = examples.example_model_card()
            change(card)
            self.assertEqual(check(card)[0], codes, label)

    def test_measured_deviation_fits_in_its_place(self):
        card = examples.example_model_card()
        path = {"positions": 32768, "kld_mean": 0.0123, "top1_agreement_pct": 97.5}
        card["recipes"][1]["deviation"] = {"reference_id": "example-model-ref-v1", "measured_utc": "2026-12-20T10:00:00Z",
                                           "prefill": path, "decode": dict(path, kld_mean=0.02)}
        self.assertEqual(check(card)[0], set())
        card["recipes"][0]["deviation"] = card["recipes"][1]["deviation"]
        self.assertEqual(check(card)[0], {"plausibility"})

    def test_card_must_be_named_after_its_model(self):
        card = examples.example_model_card()
        self.assertEqual(check(card, "leaderboard/models/example-model.json")[0], set())
        self.assertEqual(check(card, "leaderboard/models/other.json")[0], {"path"})


class DeviceProfile(unittest.TestCase):
    def test_the_example_is_valid_and_synthetic(self):
        profile = load(DEVICE_EXAMPLE)
        self.assertEqual(check(profile)[0], set())
        self.assertTrue(profile["class_id"].startswith("example-"))
        self.assertIn("Not a measurement", profile["notes"])
        self.assertEqual(validate_formats.peak_read_gb_s(profile), 200.0)

    def test_consistency_rules(self):
        cases = (
            ("faster than the bus", lambda p: p["memory_read"][-1].update(gb_s=300.0), {"plausibility"}),
            ("small read above the bus is a cache", lambda p: p["memory_read"][0].update(gb_s=300.0), set()),
            ("unsorted sizes", lambda p: p["memory_read"].reverse(), {"plausibility"}),
            ("in the future", lambda p: p.update(measured_utc="2099-01-01T00:00:00Z"), {"plausibility"}),
            ("duplicate rows", lambda p: p["row_cost"].append(copy.deepcopy(p["row_cost"][-1])), {"plausibility"}),
            ("more memory free than present", lambda p: p.update(memory_available_gib=100), {"plausibility"}),
            ("duplicate driver", lambda p: p["software"]["drivers"].append(copy.deepcopy(p["software"]["drivers"][0])),
             {"plausibility"}),
            ("no read measurement", lambda p: p.update(memory_read=[]), {"schema"}),
            ("power source unknown word", lambda p: p["power"].update(source="guess"), {"schema"}),
            ("serial number", lambda p: p["device"].update(serial_number="x"), {"schema", "privacy"}),
            ("host name field", lambda p: p.update(hostname="x"), {"schema", "privacy"}),
        )
        for label, change, codes in cases:
            profile = load(DEVICE_EXAMPLE)
            change(profile)
            self.assertEqual(check(profile)[0], codes, label)

    def test_private_values_are_found(self):
        slash = "/"
        samples = (
            "see " + slash + "home" + slash + "someone",
            "box" + "." + "local",
            ".".join(("192", "168", "1", "20")),
            "someone" + "@" + "machine",
        )
        for sample in samples:
            profile = load(DEVICE_EXAMPLE)
            profile["pitfalls"][0]["text"] = sample
            codes, _ = check(profile)
            self.assertIn("privacy", codes, sample)


class CommandLine(unittest.TestCase):
    def run_cli(self, *arguments):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(io.StringIO()):
            try:
                status = validate_formats.main(list(arguments))
            except SystemExit as stop:
                status = stop.code
        return status, stream.getvalue()

    def test_all_files_of_the_repository_are_valid(self):
        status, output = self.run_cli("--all", "--now", "2026-12-21T12:00:00Z")
        self.assertEqual(status, 0, output)
        self.assertIn("leaderboard/models/mistral5-nano.json", output)
        self.assertIn("docs/formats/examples/example-device-profile.json", output)

    def test_usage(self):
        self.assertEqual(self.run_cli()[0], 2)
        self.assertEqual(self.run_cli("--all", NANO_CARD)[0], 2)
        self.assertEqual(self.run_cli("--now", "soon", NANO_CARD)[0], 2)

    def test_a_result_file_is_not_a_card(self):
        path = os.path.join(HERE, "examples", "valid", "moe-fast.json")
        status, output = self.run_cli(path)
        self.assertEqual(status, 1)
        self.assertIn("not a model card or device profile", output)


if __name__ == "__main__":
    unittest.main()

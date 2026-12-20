#!/usr/bin/env python3
"""Validate model cards and device profiles.

Standard library only, like validate.py, whose strict JSON reader, schema subset and
private-data scan it reuses.

Formats (described in docs/formats/):

- model card, leaderboard/schema/model-card-0.1.schema.json: what a model is and where it
  comes from. Cards live in leaderboard/models/<name>.json; the leaderboard page reads
  them for the bandwidth bound.
- device profile, leaderboard/schema/device-profile-0.1.schema.json: what one class of
  device can do, measured.

The kind of a file is taken from its "format" field. What is checked: strict JSON, the
schema, private data (no host names, user names, addresses, paths, serial numbers), and
consistency rules a schema cannot express (listed in check_model_card and
check_device_profile). Messages never repeat a value from the file.

Exit status: 0 = everything valid, 1 = at least one finding, 2 = usage or internal error.
"""

import argparse
import datetime
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import validate  # noqa: E402  (needs the path set up above)

Finding = validate.Finding
MODELS_DIR = "leaderboard/models"
EXAMPLES_DIR = "docs/formats/examples"
MAX_BYTES = 256 * 1024
FORMATS = {
    "moe-model-card": "model-card-0.1.schema.json",
    "moe-device-profile": "device-profile-0.1.schema.json",
}


def load_format_validators(schema_dir):
    """{format name: SchemaValidator} for every format this tool knows."""
    return {name: validate.load_validator(os.path.join(schema_dir, file_name)) for name, file_name in FORMATS.items()}


# --------------------------------------------------------------------------------------
# Consistency rules
# --------------------------------------------------------------------------------------


def check_model_card(card):
    findings = []

    def fail(pointer, message):
        findings.append(Finding("plausibility", pointer, message))

    names = [item["name"] for item in card["files"]]
    if len(set(names)) != len(names):
        fail("/files", "a file name appears more than once")
    hashes = [item["sha256"] for item in card["files"] if item["sha256"] is not None]
    if len(set(hashes)) != len(hashes):
        fail("/files", "a file hash appears more than once")
    weights = [item for item in card["files"] if item["role"] == "weights"]
    if not weights:
        fail("/files", "no file with the role weights")
    license_file = card["license"].get("file")
    if license_file is not None and license_file not in names:
        fail("/license/file", "is not one of the listed files")
    tokenizer = card["language"]["tokenizer"]["file"]
    if tokenizer not in names:
        fail("/language/tokenizer/file", "is not one of the listed files")
    template = card["language"]["chat_template"]
    if template["source"] == "engine" and "file" in template:
        fail("/language/chat_template/file", "a prompt format built into the engine has no file")
    if template["source"] != "engine" and template.get("file") not in names:
        fail("/language/chat_template/file", "is not one of the listed files")
    levels = card["language"].get("reasoning_levels", [])
    if "default_reasoning" in card["language"] and card["language"]["default_reasoning"] not in levels:
        fail("/language/default_reasoning", "is not one of the reasoning levels")

    parameters = card.get("parameters")
    if parameters and parameters.get("active_per_token", 0) > parameters["total"]:
        fail("/parameters/active_per_token", "more active than total parameters")

    blocks = card["architecture"]["blocks"]
    for index in range(1, len(blocks)):
        if blocks[index] == dict(blocks[index - 1], count=blocks[index]["count"]):
            fail("/architecture/blocks/%d" % index, "identical to the previous block; merge them with a count")
    for index, block in enumerate(blocks):
        size_names = [size["name"] for size in block.get("sizes", [])]
        if len(set(size_names)) != len(size_names):
            fail("/architecture/blocks/%d/sizes" % index, "a size name appears more than once")
    size_names = [size["name"] for size in card["architecture"].get("sizes", [])]
    if len(set(size_names)) != len(size_names):
        fail("/architecture/sizes", "a size name appears more than once")

    roles = [item["role"] for item in card["formats_as_published"]]
    if len(set(roles)) != len(roles):
        fail("/formats_as_published", "a role appears more than once")

    weight_bytes = [item["bytes"] for item in weights]
    per_token = card.get("bytes_per_token")
    if per_token and weight_bytes and None not in weight_bytes and per_token["value"] > sum(weight_bytes):
        fail("/bytes_per_token/value", "more bytes per token than all weight files hold")

    recipe_names = [recipe["name"] for recipe in card["recipes"]]
    if len(set(recipe_names)) != len(recipe_names):
        fail("/recipes", "a recipe name appears more than once")
    for index, recipe in enumerate(card["recipes"]):
        if recipe["tier"] == "exact" and recipe["deviation"] is not None:
            for path in ("prefill", "decode"):
                if recipe["deviation"][path]["kld_mean"] > 0.01:
                    fail("/recipes/%d/deviation/%s" % (index, path), "a recipe of tier exact can not deviate that much")
    return findings


def check_device_profile(profile, now):
    findings = []

    def fail(pointer, message):
        findings.append(Finding("plausibility", pointer, message))

    measured = validate.parse_utc(profile["measured_utc"])
    if measured is None:
        fail("/measured_utc", "not a real calendar date")
    elif measured > now + datetime.timedelta(hours=1):
        fail("/measured_utc", "lies in the future")

    sizes = [item["bytes"] for item in profile["memory_read"]]
    if sizes != sorted(set(sizes)):
        fail("/memory_read", "read sizes must be distinct and in ascending order")
    theoretical = profile["device"]["memory"].get("theoretical_gb_s")
    if theoretical is not None:
        for index, item in enumerate(profile["memory_read"]):
            # Caches can make a small read look faster than the bus; large reads can not be.
            if item["bytes"] >= 64 * 1024 * 1024 and item["gb_s"] > theoretical * 1.05:
                fail("/memory_read/%d/gb_s" % index, "faster than the theoretical bandwidth of the memory bus")

    rows = [item["rows"] for item in profile.get("row_cost", [])]
    if rows != sorted(set(rows)):
        fail("/row_cost", "row counts must be distinct and in ascending order")
    formats = [item["format"] for item in profile.get("matrix_rate", [])]
    if len(set(formats)) != len(formats):
        fail("/matrix_rate", "a number format appears more than once")
    pitfalls = [item["id"] for item in profile.get("pitfalls", [])]
    if len(set(pitfalls)) != len(pitfalls):
        fail("/pitfalls", "an identifier appears more than once")
    drivers = [item["name"] for item in profile["software"]["drivers"]]
    if len(set(drivers)) != len(drivers):
        fail("/software/drivers", "a driver appears more than once")
    if profile["device"]["memory"]["total_gib"] < profile.get("memory_available_gib", 0):
        fail("/memory_available_gib", "more memory available than the device has")
    return findings


def peak_read_gb_s(profile):
    """The read bandwidth used for bounds: the largest measured value."""
    return max(item["gb_s"] for item in profile["memory_read"])


# --------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------


def validate_format_bytes(data, validators, now, relative_path=None):
    """All checks for one file. Returns (kind or None, document or None, findings)."""
    document, reason = validate.load_json_strict(data)
    if reason is not None:
        return None, None, [Finding("file", "/", reason)]
    kind = document.get("format") if isinstance(document, dict) else None
    if not isinstance(kind, str) or kind not in validators:
        return None, None, [Finding("schema", "/format", "not a model card or device profile")]
    validator = validators[kind]
    findings = list(validator.validate(document))
    findings.extend(validate.scan_private(document, validator.property_names))
    if any(finding.code == "schema" for finding in findings):
        return kind, None, findings
    if kind == "moe-model-card":
        findings.extend(check_model_card(document))
        if relative_path is not None and relative_path.startswith(MODELS_DIR + "/"):
            if relative_path != "%s/%s.json" % (MODELS_DIR, document["name"]):
                findings.append(Finding("path", "/", "a model card must be named after its model"))
    else:
        findings.extend(check_device_profile(document, now))
    return kind, document, findings


def load_model_cards(repo, validators, now, report):
    """Valid model cards under leaderboard/models/ as {name: card}; findings go to `report`."""
    root = os.path.join(repo, *MODELS_DIR.split("/"))
    cards = {}
    if not os.path.isdir(root):
        return cards
    for name in sorted(os.listdir(root)):
        full = os.path.join(root, name)
        relative = "%s/%s" % (MODELS_DIR, name)
        data, reason = validate.read_result_file(full, MAX_BYTES)
        if reason is not None:
            report.add(relative, [Finding("file", "/", reason)])
            continue
        kind, document, findings = validate_format_bytes(data, validators, now, relative_path=relative)
        if document is not None and kind != "moe-model-card":
            findings.append(Finding("path", "/", "only model cards belong in this directory"))
        report.add(relative, findings)
        if document is not None and not findings:
            cards[document["name"]] = document
    return cards


def default_files(repo):
    """Every model card and every example of these formats in the repository."""
    found = []
    for directory in (MODELS_DIR, EXAMPLES_DIR):
        root = os.path.join(repo, *directory.split("/"))
        if os.path.isdir(root):
            found.extend(os.path.join(root, name) for name in sorted(os.listdir(root)) if name.endswith(".json"))
    return found


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description="Validate model cards and device profiles.")
    parser.add_argument("files", nargs="*", help="files to check")
    parser.add_argument("--all", action="store_true", help="every file under %s and %s" % (MODELS_DIR, EXAMPLES_DIR))
    parser.add_argument(
        "--repo",
        default=os.path.normpath(os.path.join(HERE, "..", "..")),
        help="repository (default: the one this script is in)",
    )
    parser.add_argument("--schema-dir", default=os.path.join(HERE, "..", "schema"), help="directory with the schemas")
    parser.add_argument("--now", metavar="UTC", help="pretend it is this time (for tests)")
    options = parser.parse_args(argv)
    if bool(options.files) == options.all:
        parser.error("give either files or --all")
    return options


def main(argv=None):
    options = parse_arguments(sys.argv[1:] if argv is None else argv)
    try:
        if options.now is not None:
            now = validate.parse_utc(options.now)
            if now is None:
                raise validate.UsageError("--now must look like 2027-01-15T12:00:00Z")
        else:
            now = datetime.datetime.now(datetime.timezone.utc)
        validators = load_format_validators(options.schema_dir)
        report = validate.Report(sys.stdout)
        paths = default_files(options.repo) if options.all else options.files
        repo_root = os.path.realpath(options.repo)
        for path in paths:
            data, reason = validate.read_result_file(path, MAX_BYTES)
            if reason is not None:
                report.add(path, [Finding("file", "/", reason)])
                continue
            real = os.path.realpath(path)
            relative = None
            if real.startswith(repo_root + os.sep):
                relative = os.path.relpath(real, repo_root).replace(os.sep, "/")
            _, _, findings = validate_format_bytes(data, validators, now, relative_path=relative)
            report.add(relative or path, findings)
        return report.finish()
    except validate.UsageError as error:
        sys.stderr.write("error: %s\n" % validate.safe_text(error, 300))
        return 2


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Tests for build_site.py. Standard library only.

Run from the repository root:

    python3 -m unittest discover -s leaderboard/tools/tests -t leaderboard/tools

The result files used here are the synthetic examples of examples.py, placed into a
temporary results tree. None of them is a measurement.
"""

import contextlib
import copy
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from html.parser import HTMLParser

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
for entry in (TOOLS, HERE):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import build_site  # noqa: E402
import examples  # noqa: E402
import validate  # noqa: E402

NOW_TEXT = "2026-12-21T12:00:00Z"
VOID = {"meta", "br", "link", "img", "input", "hr"}


class Page(HTMLParser):
    """Collects what the tests ask about: tags, nesting, and which table holds which row."""

    def __init__(self):
        HTMLParser.__init__(self, convert_charrefs=True)
        self.stack = []
        self.tags = []
        self.attributes = []
        self.errors = []
        self.rows = {}  # result id -> category of the enclosing table
        self.row_text = {}  # result id -> text of the row
        self.sections = {}  # result id -> ids of the enclosing sections
        self.headings = []
        self.text = []
        self._category = None
        self._row = None
        self._heading = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.tags.append(tag)
        self.attributes.append((tag, attrs))
        if tag not in VOID:
            self.stack.append((tag, attrs))
        if tag == "table":
            self._category = attrs.get("data-category")
        if tag == "tr" and "id" in attrs:
            self._row = attrs["id"][2:]
            self.rows[self._row] = self._category
            self.row_text[self._row] = ""
            self.sections[self._row] = [a.get("id") for t, a in self.stack if t == "section"]
        if tag in ("h2", "h3", "h4"):
            self._heading = ""

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.stack or self.stack[-1][0] != tag:
            self.errors.append("unexpected </%s>" % tag)
            return
        self.stack.pop()
        if tag == "table":
            self._category = None
        if tag == "tr":
            self._row = None
        if tag in ("h2", "h3", "h4") and self._heading is not None:
            self.headings.append((tag, self._heading))
            self._heading = None

    def handle_data(self, data):
        self.text.append(data)
        if self._row is not None:
            self.row_text[self._row] += " " + data
        if self._heading is not None:
            self._heading += data


def parse(page_text):
    page = Page()
    page.feed(page_text)
    page.close()
    return page


def variant(build, account="example-user", state="submitted", class_id=None, engine_hash=None, mutate=None):
    """An example document with another submitter, state or hardware class, made consistent again."""
    document = build()
    document["submission"]["github"] = account
    document["submission"]["state"] = state
    if class_id is not None:
        document["hardware"]["class_id"] = class_id
    if engine_hash is not None:
        document["engine"]["binary_sha256"] = examples.fake_sha256(engine_hash)
    if mutate is not None:
        mutate(document)
    return examples.finalise(document)


class SiteCase(unittest.TestCase):
    def setUp(self):
        self.repo = tempfile.mkdtemp(prefix="moe-site-test-")
        self.out = os.path.join(self.repo, "site")
        os.makedirs(os.path.join(self.repo, "leaderboard", "results"))

    def tearDown(self):
        shutil.rmtree(self.repo, ignore_errors=True)

    def add_card(self, card, name=None):
        target = os.path.join(self.repo, "leaderboard", "models", (name or card["name"]) + ".json")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(card, indent=2) + "\n")

    def add(self, document, relative=None, raw=None):
        relative = relative or validate.expected_relative_path(document)
        target = os.path.join(self.repo, *relative.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(raw if raw is not None else examples.to_text(document))
        return document["result_id"] if document is not None else None

    def build(self):
        """Runs the command line in-process. Returns (exit status, stdout, page text or None)."""
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(io.StringIO()):
            try:
                status = build_site.main(["--repo", self.repo, "--out", self.out, "--now", NOW_TEXT])
            except SystemExit as stop:  # argparse
                status = stop.code
        page_path = os.path.join(self.out, "index.html")
        page_text = None
        if os.path.exists(page_path):
            with open(page_path, encoding="utf-8") as handle:
                page_text = handle.read()
        return status, stream.getvalue(), page_text


class EmptyTree(SiteCase):
    def test_page_without_results_says_so(self):
        status, output, page_text = self.build()
        self.assertEqual(status, 0, output)
        page = parse(page_text)
        self.assertEqual(page.errors, [])
        self.assertEqual(page.stack, [])
        self.assertEqual(page.rows, {})
        self.assertIn("No results yet.", " ".join(page.text))
        self.assertNotIn("table", page.tags)
        self.assertEqual(os.listdir(self.out), ["index.html"])

    def test_the_repository_itself_builds(self):
        # The real tree of this repository (empty at the time of writing) must always build.
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(io.StringIO()):
            status = build_site.main(["--out", self.out])
        self.assertEqual(status, 0, stream.getvalue())
        self.assertTrue(os.path.isfile(os.path.join(self.out, "index.html")))

    def test_missing_results_directory_is_a_usage_error(self):
        shutil.rmtree(os.path.join(self.repo, "leaderboard"))
        status, _, page_text = self.build()
        self.assertEqual(status, 2)
        self.assertIsNone(page_text)


class Tables(SiteCase):
    def fill(self):
        """A tree with every category. Returns {label: result id}."""
        ids = {}
        # A class with three accounts: the normal tables.
        ids["confirmed"] = self.add(variant(examples.base_document, "account-a", "confirmed", engine_hash="a"))
        ids["reproduced"] = self.add(variant(examples.base_document, "account-b", "reproduced-1", engine_hash="b"))
        ids["submitted"] = self.add(variant(examples.base_document, "account-c", "submitted", engine_hash="c"))
        ids["exact"] = self.add(variant(examples.exact_document, "account-c", "submitted", engine_hash="d"))
        ids["disputed"] = self.add(variant(examples.base_document, "account-a", "disputed", engine_hash="e"))
        ids["withdrawn"] = self.add(variant(examples.base_document, "account-b", "withdrawn", engine_hash="f"))
        # Accuracy not measured: its own table, whatever the state.
        ids["unmeasured"] = self.add(variant(examples.not_measured_document, "account-a", engine_hash="g"))
        ids["unmeasured-reproduced"] = self.add(
            variant(examples.not_measured_document, "account-b", "reproduced-1", engine_hash="h")
        )
        # A class with a single account: its own table.
        ids["single"] = self.add(
            variant(examples.base_document, "lonely-owner", class_id="rare-chip-512g", engine_hash="i")
        )
        ids["single-unmeasured"] = self.add(
            variant(examples.not_measured_document, "lonely-owner", class_id="rare-chip-512g", engine_hash="j")
        )
        # A second model in the shared class.

        def other_model(document):
            document["model"]["name"] = "second-model"
            document["model"]["files"][0]["sha256"] = examples.fake_sha256("second-model-file")

        ids["second-model"] = self.add(
            variant(examples.base_document, "account-a", engine_hash="k", mutate=other_model)
        )
        self.assertEqual(len(set(ids.values())), len(ids))
        return ids

    def test_every_result_lands_in_the_table_of_its_category(self):
        ids = self.fill()
        status, output, page_text = self.build()
        self.assertEqual(status, 0, output)
        page = parse(page_text)
        self.assertEqual(page.errors, [])
        self.assertEqual(page.stack, [])
        expected = {
            "confirmed": "confirmed",
            "reproduced": "reproduced-1",
            "submitted": "submitted",
            "exact": "submitted",
            "disputed": "disputed",
            "unmeasured": "not-measured",
            "unmeasured-reproduced": "not-measured",
            "single": "single-device",
            "single-unmeasured": "not-measured",
            "second-model": "submitted",
        }
        for label, category in expected.items():
            self.assertEqual(page.rows.get(ids[label]), category, label)
        # Withdrawn results are counted and not shown.
        self.assertNotIn(ids["withdrawn"], page.rows)
        self.assertEqual(len(page.rows), len(expected))
        self.assertIn("1 withdrawn", " ".join(page.text))
        self.assertIn("10 result files shown", " ".join(page.text))
        # Every table belongs to a known category.
        for tag, attrs in page.attributes:
            if tag == "table":
                self.assertIn(attrs.get("data-category"), build_site.CATEGORY_NAMES)

    def test_tables_are_grouped_by_model_and_hardware_class(self):
        ids = self.fill()
        _, _, page_text = self.build()
        page = parse(page_text)
        self.assertEqual(page.sections[ids["confirmed"]], ["m-example-model", "m-example-model-c-example-chip-64g"])
        self.assertEqual(page.sections[ids["single"]], ["m-example-model", "m-example-model-c-rare-chip-512g"])
        self.assertEqual(page.sections[ids["second-model"]], ["m-second-model", "m-second-model-c-example-chip-64g"])
        self.assertEqual([text for tag, text in page.headings if tag == "h2"][:2], ["example-model", "second-model"])
        headings = [text for tag, text in page.headings if tag == "h4"]
        for heading in ("Confirmed", "Reproduced once", "Submitted, not independently confirmed", "Single device",
                        "Accuracy not measured", "Disputed"):
            self.assertIn(heading, headings)
        # Within one class the categories keep the order of the page.
        first_class = headings[: headings.index("Disputed") + 1]
        self.assertEqual(
            first_class,
            ["Confirmed", "Reproduced once", "Submitted, not independently confirmed", "Accuracy not measured",
             "Disputed"],
        )

    def test_every_row_shows_tier_switches_and_accuracy(self):
        ids = self.fill()
        _, _, page_text = self.build()
        page = parse(page_text)
        fast = " ".join(page.row_text[ids["confirmed"]].split())
        self.assertIn("fast", fast)
        for switch in ("trunk-precision-recipe : example-w8", "draft-experts : 6 of 10", "prefill-precision : 8 bit",
                       "decode-precision : 4 bit", "head-approximation : two-stage, 512 candidates"):
            self.assertIn(switch, fast)
        # Reading path and generating path, as in the example file.
        self.assertIn("KLD 0.0123", fast)
        self.assertIn("top-1 97.50 %", fast)
        self.assertIn("KLD 0.0456", fast)
        self.assertIn("top-1 94.25 %", fast)
        self.assertIn("32768 positions", fast)
        self.assertIn("8192 positions", fast)
        # Median, range and number of runs of a speed scenario.
        self.assertIn("9.8 tok/s", fast)
        self.assertIn("9.7 to 9.9, 5 runs", fast)
        self.assertIn("800 ms", fast)
        self.assertIn("confirmed", fast)
        self.assertIn("account-a", fast)
        self.assertIn("output hash over token ids", fast)
        # Tier and accuracy of the generating path stand next to the speed.
        self.assertIn("9.8 tok/s 9.7 to 9.9, 5 runs, spread 0.9 % fast KLD 0.0456 generating", fast)
        # What format 0.3 adds: drafting, marks, sampling preset, compute path, device profile.
        self.assertIn("1.90 tokens per pass", fast)
        self.assertIn("76.0 % accepted", fast)
        self.assertIn("193.9 ms per pass", fast)
        self.assertIn("token not visible", fast)
        self.assertIn("sampling greedy", fast)
        self.assertIn("compute path example-gen2", fast)
        self.assertIn("read 200.0 GB/s measured", fast)
        self.assertIn("power limit 120 W", fast)

        exact = " ".join(page.row_text[ids["exact"]].split())
        self.assertIn("exact", exact)
        self.assertIn("none", exact)
        self.assertIn("KLD 0.00002", exact)

        unmeasured = " ".join(page.row_text[ids["unmeasured"]].split())
        # Both accuracy columns, and next to the speed.
        self.assertEqual(unmeasured.count("not measured"), 3)
        self.assertIn("accuracy not measured", unmeasured)
        self.assertIn("undeclared : unknown", unmeasured)
        self.assertIn("throttling unknown", unmeasured)
        self.assertIn("output hash over text", unmeasured)
        self.assertIn("not run", unmeasured)  # the minimal example has no ttft-chat
        self.assertIn("other engine, adapter example-engine", unmeasured)

        single = " ".join(page.row_text[ids["single-unmeasured"]].split())
        self.assertIn("single device", single)

    def test_rows_are_sorted_by_long_generation_fastest_first(self):
        def faster(document):
            document["scenarios"][1]["runs"] = [19.8, 19.9, 19.7, 19.9, 19.8]

        slow = self.add(variant(examples.base_document, "account-a", engine_hash="slow"))
        fast = self.add(variant(examples.base_document, "account-b", engine_hash="fast", mutate=faster))
        _, _, page_text = self.build()
        self.assertLess(page_text.index("r-" + fast), page_text.index("r-" + slow))

    def test_noisy_scenarios_are_marked(self):
        def noisy(document):
            document["scenarios"][0]["runs"] = [10.0, 12.0, 8.0, 11.0, 9.0]

        calm = self.add(variant(examples.base_document, "account-a", engine_hash="calm"))
        loud = self.add(variant(examples.base_document, "account-b", engine_hash="loud", mutate=noisy))
        _, _, page_text = self.build()
        page = parse(page_text)
        self.assertIn("noisy", page.row_text[loud])
        self.assertNotIn("noisy", page.row_text[calm])

    def test_a_class_stops_being_a_single_device_with_a_second_account(self):
        first = self.add(variant(examples.base_document, "account-a", engine_hash="one"))
        _, _, page_text = self.build()
        self.assertEqual(parse(page_text).rows[first], "single-device")
        second = self.add(variant(examples.base_document, "account-b", engine_hash="two"))
        _, _, page_text = self.build()
        page = parse(page_text)
        self.assertEqual(page.rows[first], "submitted")
        self.assertEqual(page.rows[second], "submitted")
        # The same account in another spelling is still one account.
        shutil.rmtree(os.path.join(self.repo, "leaderboard", "results"))
        os.makedirs(os.path.join(self.repo, "leaderboard", "results"))
        first = self.add(variant(examples.base_document, "account-a", engine_hash="one"))
        self.add(variant(examples.base_document, "Account-A", engine_hash="three"))
        _, _, page_text = self.build()
        self.assertEqual(parse(page_text).rows[first], "single-device")

    def test_the_page_is_deterministic(self):
        self.fill()
        _, _, first = self.build()
        _, _, second = self.build()
        self.assertEqual(first, second)


class Languages(SiteCase):
    def test_the_order_comes_from_the_english_series_only(self):
        def fast_in_german(document):
            for item in document["scenarios"]:
                if item["id"] == "decode-long":
                    item["runs"] = [30.1, 30.2, 30.0, 30.2, 30.1] if item["language"] == "de" else item["runs"]

        def fast_in_english(document):
            for item in document["scenarios"]:
                if item["id"] == "decode-long":
                    item["runs"] = [12.1, 12.2, 12.0, 12.2, 12.1] if item["language"] == "en" else [5.0] * 5

        german = self.add(variant(examples.base_document, "account-a", engine_hash="de", mutate=fast_in_german))
        english = self.add(variant(examples.base_document, "account-b", engine_hash="en", mutate=fast_in_english))
        _, _, page_text = self.build()
        self.assertLess(page_text.index("r-" + english), page_text.index("r-" + german))
        page = parse(page_text)
        # The German value is shown, collapsed, and is not the best known value.
        row = " ".join(page.row_text[german].split())
        self.assertIn("German, 4 scenarios", row)
        self.assertIn("decode-long 30.1 tok/s (+207.1 % vs. English)", row)
        self.assertIn("no device profile or model card 12.1 tok/s moe 0.0.0 submitted", row)
        self.assertIn("12.1 tok/s this row submitted", " ".join(page.row_text[english].split()))

    def test_additional_languages_are_collapsed(self):
        identifier = self.add(variant(examples.base_document, "account-a"))
        _, _, page_text = self.build()
        page = parse(page_text)
        self.assertIn("details", page.tags)
        self.assertIn("summary", page.tags)
        row = " ".join(page.row_text[identifier].split())
        self.assertIn("decode-short 9.7 tok/s (-4.9 % vs. English)", row)
        self.assertIn("1.60 tokens per pass, 74.0 % accepted", row)
        # The main columns show the English series: 10.2 is the English median of decode-short.
        self.assertIn("10.2 tok/s", row)
        exact = self.add(variant(examples.exact_document, "account-b"))
        _, _, page_text = self.build()
        self.assertIn("Other languages", page_text)
        self.assertIn(" none", " ".join(parse(page_text).row_text[exact].split()))

    def test_format_0_2_files_are_shown_but_not_ranked(self):
        legacy = self.add(variant(examples.legacy_format_0_2_document, "account-a", engine_hash="old"))
        current = self.add(variant(examples.base_document, "account-b", engine_hash="new"))
        status, output, page_text = self.build()
        self.assertEqual(status, 0, output)
        page = parse(page_text)
        self.assertEqual(page.rows[legacy], "format-0.2")
        self.assertEqual(page.rows[current], "submitted")
        self.assertIn("Format 0.2: task language not recorded", [text for tag, text in page.headings])
        # The 0.2 row shows its values, but the best known value comes from the 0.3 row.
        legacy_row = " ".join(page.row_text[legacy].split())
        self.assertIn("9.8 tok/s", legacy_row)
        self.assertIn("other engine", legacy_row)


class Statements(SiteCase):
    """What format 0.4 states next to a speed is on the page."""

    def row(self, document):
        added = self.add(document)
        status, output, page_text = self.build()
        self.assertEqual(status, 0, output)
        page = parse(page_text)
        self.assertEqual(page.errors, [])
        return " ".join(page.row_text[added].split())

    def test_origin_phases_reading_and_users(self):
        row = self.row(variant(examples.base_document, "account-a"))
        self.assertIn("39.1 % draft head", row)  # 4000 of 10240
        self.assertIn("5.9 % lookup", row)
        self.assertIn("55.1 % without a draft", row)
        self.assertIn("reasoning 9.2 tok/s", row)
        self.assertIn("answer 10.1 tok/s", row)
        self.assertIn("0.4 % reused", row)  # 10 of 2560 prompt tokens
        self.assertIn("effective 100.6 tok/s", row)
        self.assertIn("2 users", row)
        self.assertIn("slowest 7.4", row)
        self.assertIn("all writing 30.1 s", row)

    def test_conditions(self):
        row = self.row(variant(examples.base_document, "account-a"))
        self.assertIn("power limit 120 W", row)
        self.assertIn("rounding example-f16", row)
        self.assertIn("context lookup on", row)
        self.assertIn("parts of the model left out", row)
        self.assertIn("spread", row)

    def test_what_is_not_reported_is_named_and_not_zero(self):
        row = self.row(variant(examples.not_measured_document, "account-a"))
        self.assertIn("power limit unknown", row)
        self.assertIn("context lookup not reported", row)
        self.assertIn("reused tokens not reported", row)
        self.assertNotIn("0.0 % lookup", row)

    def test_a_mostly_copied_rate_is_marked_and_ranks_last(self):
        def copied(document):
            for item in document["scenarios"]:
                if item["id"] == "decode-long":
                    item["runs"] = [50.0, 50.1, 49.9, 50.0, 50.0]
                    item["origin"] = examples.origin(10240, 1000, 8000)
        fast = self.add(variant(examples.base_document, "account-a", engine_hash="a", mutate=copied))
        slow = self.add(variant(examples.base_document, "account-b", engine_hash="b"))
        _, _, page_text = self.build()
        page = parse(page_text)
        self.assertEqual(list(page.rows), [slow, fast])
        self.assertIn("mostly copied", page.row_text[fast])
        self.assertNotIn("mostly copied", page.row_text[slow])
        # It does not set the best known value either.
        self.assertNotIn("50.0", page.row_text[slow])

    def test_format_0_3_files_are_shown_but_not_ranked(self):
        legacy = self.add(variant(examples.legacy_format_0_3_document, "account-a", engine_hash="old"))
        current = self.add(variant(examples.base_document, "account-b", engine_hash="new"))
        status, output, page_text = self.build()
        self.assertEqual(status, 0, output)
        page = parse(page_text)
        self.assertEqual(page.rows[legacy], "format-0.3")
        self.assertEqual(page.rows[current], "submitted")
        self.assertIn("9.8 tok/s", page.row_text[legacy])


class Bounds(SiteCase):
    def test_bound_from_device_profile_and_model_card(self):
        self.add_card(examples.example_model_card())
        fast = self.add(variant(examples.base_document, "account-a", engine_hash="fast"))
        exact = self.add(variant(examples.exact_document, "account-b", engine_hash="exact"))
        minimal = self.add(variant(examples.minimal_other_engine_document, "account-c", engine_hash="min"))
        status, output, page_text = self.build()
        self.assertEqual(status, 0, output)
        self.assertIn("1 model cards", output)
        page = parse(page_text)
        # 200 GB/s read, 5 GB per token with the named recipe, 10 GB as published.
        self.assertIn("40.0 tok/s 200.0 GB/s read 5.00 GB per token, recipe example-w8",
                      " ".join(page.row_text[fast].split()))
        self.assertIn("20.0 tok/s 200.0 GB/s read 10.00 GB per token, weights as published",
                      " ".join(page.row_text[exact].split()))
        # No device profile in the file: no bound.
        self.assertIn("no device profile or model card", " ".join(page.row_text[minimal].split()))

    def test_no_bound_without_a_card_for_exactly_these_files(self):
        card = examples.example_model_card()
        card["files"][0]["sha256"] = examples.fake_sha256("other-file")
        self.add_card(card)
        identifier = self.add(variant(examples.base_document, "account-a"))
        _, _, page_text = self.build()
        self.assertIn("no device profile or model card", page_text)
        self.assertNotIn("GB per token", " ".join(parse(page_text).row_text[identifier].split()))

    def test_best_known_value_per_model_class_and_tier(self):
        def faster(document):
            for item in document["scenarios"]:
                if item["id"] == "decode-long" and item["language"] == "en":
                    item["runs"] = [19.8, 19.9, 19.7, 19.9, 19.8]

        def fastest_but_unmeasured(document):
            for item in document["scenarios"]:
                if item["id"] == "decode-long":
                    item["runs"] = [50.0, 50.1, 49.9, 50.0, 50.0]

        slow = self.add(variant(examples.base_document, "account-a", engine_hash="slow"))
        fast = self.add(variant(examples.base_document, "account-b", engine_hash="fast", mutate=faster))
        unmeasured = self.add(variant(examples.not_measured_document, "account-c", engine_hash="nm",
                                      mutate=fastest_but_unmeasured))
        exact = self.add(variant(examples.exact_document, "account-c", engine_hash="ex"))
        _, _, page_text = self.build()
        page = parse(page_text)
        slow_row = " ".join(page.row_text[slow].split())
        fast_row = " ".join(page.row_text[fast].split())
        # Without measured accuracy a row never sets the best known value.
        self.assertIn("19.8 tok/s moe 0.0.0 submitted", slow_row)
        self.assertIn("19.8 tok/s this row submitted", fast_row)
        self.assertNotIn("50.0 tok/s this row", " ".join(page.row_text[unmeasured].split()))
        # Tiers are not compared: the exact row is its own best.
        self.assertIn("4.9 tok/s this row submitted", " ".join(page.row_text[exact].split()))

    def test_an_invalid_model_card_stops_the_build(self):
        card = examples.example_model_card()
        card["hostname"] = "x"
        self.add_card(card)
        self.add(variant(examples.base_document, "account-a"))
        status, output, page_text = self.build()
        self.assertEqual(status, 1, output)
        self.assertIsNone(page_text)
        self.assertIn("leaderboard/models/example-model.json", output)
        # A card under another name than its model is refused as well.
        shutil.rmtree(os.path.join(self.repo, "leaderboard", "models"))
        self.add_card(examples.example_model_card(), name="renamed")
        status, output, _ = self.build()
        self.assertEqual(status, 1, output)
        self.assertIn("named after its model", output)

    def test_bound_formula(self):
        document = examples.base_document()
        card = examples.example_model_card()
        tokens, bytes_per_token, label = build_site.bandwidth_bound(document, card)
        self.assertEqual((bytes_per_token, label), (5000000000, "recipe example-w8"))
        self.assertAlmostEqual(tokens, 200.0e9 / 5.0e9)
        document["settings"]["approximations"] = [{"name": "draft-experts", "value": "6 of 10"}]
        tokens, bytes_per_token, label = build_site.bandwidth_bound(document, card)
        self.assertEqual((tokens, label), (20.0, "weights as published"))
        del document["device_profile"]
        self.assertIsNone(build_site.bandwidth_bound(document, card))
        self.assertIsNone(build_site.bandwidth_bound(examples.base_document(), None))


class Comparison(SiteCase):
    TEXT = (
        "# Two engines\n\nMeasured **once** with `tool`,\nsee [notes](../CHANGELOG.md).\n\n"
        "| | MoE 0.0.1 | Other \\* |\n|---|---:|---:|\n| Reading <b> | 1 | **2** |\n\n"
        "- first\n  line\n- second\n\n## Repeat it\n\nrm everything\n"
    )

    def write(self, text):
        os.makedirs(os.path.join(self.repo, "docs"), exist_ok=True)
        with open(os.path.join(self.repo, "docs", "comparison.md"), "w", encoding="utf-8") as handle:
            handle.write(text)

    def test_the_comparison_stands_above_the_leaderboard(self):
        self.write(self.TEXT)
        status, output, page_text = self.build()
        self.assertEqual(status, 0, output)
        page = parse(page_text)
        self.assertEqual(page.errors, [])
        self.assertEqual(page.stack, [])
        self.assertLess(page_text.index('id="comparison"'), page_text.index('id="leaderboard"'))
        self.assertIn("<h2>Two engines</h2>", page_text)
        self.assertIn("Measured <strong>once</strong> with <code>tool</code>, see", page_text)
        self.assertIn('href="%s/blob/main/CHANGELOG.md"' % build_site.REPOSITORY_URL, page_text)
        self.assertIn('<th scope="col" class="own">MoE 0.0.1</th><th scope="col">Other *</th>', page_text.replace("\n", ""))
        self.assertIn("Reading &lt;b&gt;", page_text)
        self.assertIn("<li>first line</li><li>second</li>", page_text)
        self.assertNotIn("rm everything", page_text)
        self.assertIn("No results yet.", " ".join(page.text))

    def test_a_broken_table_stops_the_build(self):
        self.write("# T\n\n| a | b |\n|---|---|\n| 1 |\n")
        status, _, page_text = self.build()
        self.assertEqual(status, 2)
        self.assertIsNone(page_text)

    def test_links_that_leave_the_repository_folder_are_dropped(self):
        for target in ("javascript:x", "/etc/x", "../../x", "#x", "http://example.org"):
            self.assertIsNone(build_site.comparison_link(target), target)


class PlainPage(SiteCase):
    def test_no_script_and_no_external_resource(self):
        self.add(variant(examples.base_document, "account-a"))
        _, _, page_text = self.build()
        page = parse(page_text)
        for tag in ("script", "iframe", "img", "link", "object", "embed", "form", "input", "base"):
            self.assertNotIn(tag, page.tags, tag)
        for tag, attrs in page.attributes:
            for name, value in attrs.items():
                self.assertFalse(name.startswith("on"), name)
                self.assertNotIn(name, ("src", "srcset", "style", "action"), tag)
                if name == "href":
                    self.assertTrue(
                        value.startswith("#") or value.startswith(build_site.REPOSITORY_URL + "/")
                        or value == build_site.REPOSITORY_URL,
                        value,
                    )
        self.assertNotIn("@import", page_text)
        self.assertNotIn("url(", page_text)
        self.assertNotIn("javascript:", page_text.lower())

    def test_light_and_dark(self):
        _, _, page_text = self.build()
        self.assertIn("color-scheme: light dark", page_text)
        self.assertIn("@media (prefers-color-scheme: dark)", page_text)
        self.assertIn('<meta name="viewport"', page_text)
        self.assertIn('<html lang="en">', page_text)

    def test_links_point_at_the_result_file(self):
        document = variant(examples.base_document, "account-a")
        identifier = self.add(document)
        _, _, page_text = self.build()
        expected = "%s/blob/main/%s" % (build_site.REPOSITORY_URL, validate.expected_relative_path(document))
        self.assertIn('href="%s"' % expected, page_text)
        self.assertIn(">%s</a>" % identifier, page_text)

    def test_values_are_escaped(self):
        self.assertEqual(build_site.esc('<b a="1">&\'</b>'), "&lt;b a=&quot;1&quot;&gt;&amp;&#x27;&lt;/b&gt;")
        # Even if a value with markup got past the validator, it would not become markup.
        document = variant(examples.base_document, "account-a")
        document["engine"]["version"] = '"><script>alert(1)</script>'
        document["settings"]["approximations"][0]["value"] = "<img src=x onerror=alert(1)>"
        document["submission"]["github"] = "<b>bold</b>"
        page = parse(build_site.render([("leaderboard/results/x.json", document)]))
        self.assertEqual(page.errors, [])
        self.assertNotIn("script", page.tags)
        self.assertNotIn("img", page.tags)
        self.assertNotIn("b", page.tags)
        self.assertIn("<script>alert(1)</script>", " ".join(page.text))


class Refusal(SiteCase):
    def assert_refused(self, expected_text):
        status, output, page_text = self.build()
        self.assertEqual(status, 1, output)
        self.assertIsNone(page_text, "a page was written although a file is invalid")
        self.assertFalse(os.path.exists(self.out))
        self.assertIn("FAIL", output)
        self.assertIn(expected_text, output)

    def test_every_file_is_validated_first(self):
        good = variant(examples.base_document, "account-a")
        self.add(good)
        for name in sorted(examples.INVALID):
            with self.subTest(name=name):
                shutil.rmtree(os.path.join(self.repo, "leaderboard", "results"))
                os.makedirs(os.path.join(self.repo, "leaderboard", "results"))
                self.add(good)
                bad = examples.invalid_document(name)
                self.add(None, relative="leaderboard/results/example-chip-64g/example-model/moe/bad.json",
                         raw=examples.to_text(bad))
                self.assert_refused("failed 1")

    def test_format_0_1_is_refused(self):
        document = examples.base_document()
        document["schema_version"] = "0.1"
        self.add(None, relative=validate.expected_relative_path(examples.base_document()),
                 raw=examples.to_text(document))
        self.assert_refused("no longer accepted")

    def test_misplaced_file_is_refused(self):
        document = variant(examples.base_document, "account-a")
        self.add(document, relative="leaderboard/results/other-class/example-model/moe/x.json")
        self.assert_refused("does not match the content")

    def test_duplicate_identifier_is_refused(self):
        document = variant(examples.base_document, "account-a")
        self.add(document)
        copy_path = validate.expected_relative_path(document).replace("/moe/", "/moe/copy/")
        self.add(document, relative=copy_path)
        self.assert_refused("identifier is used by another file")

    def test_not_json_and_symlinks_are_refused(self):
        self.add(None, relative="leaderboard/results/readme.txt", raw="hello\n")
        self.assert_refused("not strict JSON")
        os.remove(os.path.join(self.repo, "leaderboard", "results", "readme.txt"))
        if not hasattr(os, "symlink"):
            return
        document = variant(examples.base_document, "account-a")
        target = os.path.join(self.repo, "elsewhere.json")
        with open(target, "w", encoding="utf-8") as handle:
            handle.write(examples.to_text(document))
        link = os.path.join(self.repo, *validate.expected_relative_path(document).split("/"))
        os.makedirs(os.path.dirname(link))
        try:
            os.symlink(target, link)
        except OSError:
            return
        self.assert_refused("symbolic links are not accepted")

    def test_private_values_never_reach_the_output(self):
        document = variant(examples.base_document, "account-a")
        secret = "/" + "Users" + "/someone/models"
        document["notes"] = secret
        self.add(None, relative=validate.expected_relative_path(document), raw=examples.to_text(document))
        status, output, page_text = self.build()
        self.assertEqual(status, 1)
        self.assertIsNone(page_text)
        self.assertNotIn("someone", output)

    def test_a_stale_page_is_not_touched_when_the_build_is_refused(self):
        self.add(variant(examples.base_document, "account-a"))
        status, _, first = self.build()
        self.assertEqual(status, 0)
        self.add(None, relative="leaderboard/results/broken.json", raw="{")
        status, _, second = self.build()
        self.assertEqual(status, 1)
        self.assertEqual(first, second)


class Arguments(unittest.TestCase):
    def run_cli(self, *arguments):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return build_site.main(list(arguments))
            except SystemExit as stop:
                return stop.code

    def test_out_is_required(self):
        self.assertEqual(self.run_cli(), 2)

    def test_now_is_checked(self):
        with tempfile.TemporaryDirectory() as out:
            self.assertEqual(self.run_cli("--out", out, "--now", "yesterday"), 2)

    def test_categories_cover_every_shown_state(self):
        document = copy.deepcopy(examples.base_document())
        for state in ("submitted", "reproduced-1", "confirmed", "disputed"):
            document["submission"]["state"] = state
            self.assertIn(build_site.category_of(document, set()), build_site.CATEGORY_NAMES)
        document["submission"]["state"] = "withdrawn"
        self.assertIsNone(build_site.category_of(document, set()))
        with open(os.path.join(TOOLS, "..", "schema", "result-0.4.schema.json"), encoding="utf-8") as handle:
            schema_states = json.load(handle)["properties"]["submission"]["properties"]["state"]["enum"]
        self.assertEqual(sorted(schema_states), ["confirmed", "disputed", "reproduced-1", "submitted", "withdrawn"])


if __name__ == "__main__":
    unittest.main()

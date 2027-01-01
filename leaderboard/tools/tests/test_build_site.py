#!/usr/bin/env python3
"""Tests for build_site.py. Standard library only.

Run from the repository root:

    python3 -m unittest discover -s leaderboard/tools/tests -t leaderboard/tools

The result files used here are the synthetic examples of examples.py, placed into a
temporary results tree. None of them is a measurement.
"""

import base64
import contextlib
import copy
import hashlib
import html
import io
import json
import os
import re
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
import front  # noqa: E402
import show  # noqa: E402
import story  # noqa: E402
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


def chat_series(document, language="en"):
    """The chat series of a document in one language."""
    return next(item for item in document["scenarios"]
                if item["id"] == "ttft-chat" and item["language"] == language)


class FirstToken(SiteCase):
    """A chat answer without text was timed at its end. That is no time to a first token."""

    def pair(self, end=700.0, text=800.0):
        """Two rows of one ranking: account-a with an answer without text, account-b with text."""
        def chat(value, marks):
            def mutate(document):
                runs = [value - 2, value - 1, value, value + 1, value + 2]
                document["scenarios"] = [item for item in document["scenarios"] if item["id"] != "ttft-chat"]
                document["scenarios"].append(examples.scenario("ttft-chat", runs, language="en", **marks))
            return mutate
        marked = self.add(variant(examples.base_document, "account-a", engine_hash="end",
                                  mutate=chat(end, {"marks": ["token-not-visible"]})))
        visible = self.add(variant(examples.base_document, "account-b", engine_hash="text", mutate=chat(text, {})))
        return marked, visible

    def rows(self):
        status, output, page_text = self.build()
        self.assertEqual(status, 0, output)
        page = parse(page_text)
        self.assertEqual(page.errors, [])
        return {name: " ".join(text.split()) for name, text in page.row_text.items()}

    def test_an_answer_without_text_is_never_the_best_first_token(self):
        marked, visible = self.pair()
        rows = self.rows()
        self.assertIn("best known 800", rows[visible])
        self.assertIn("best known 800", rows[marked])
        self.assertNotIn("best known 700", rows[visible] + rows[marked])
        self.assertIn("700 ms", rows[marked])  # the value stays readable

    def test_only_answers_without_text_give_no_best_first_token(self):
        def mark(document):
            chat_series(document)["marks"] = ["token-not-visible"]

        document = variant(examples.base_document, "account-a", mutate=mark)
        best = build_site.arrange([("x", document)])[3]
        self.assertIsNone(build_site.best_for(best, document, "ttft-chat"))
        # One token is what a reading scenario asks for: its mark changes nothing there.
        for name in ("prefill-512", "prefill-8k"):
            self.assertIn("token-not-visible", build_site.scenario_of(document, name)["marks"])
            self.assertIsNotNone(build_site.best_for(best, document, name))

    def test_the_end_of_an_answer_is_named_as_such(self):
        marked, visible = self.pair()
        rows = self.rows()
        self.assertIn("end of answer, no text", rows[marked])
        self.assertNotIn("end of answer, no text", rows[visible])
        # Both reading columns keep their label, the chat column has the new one instead.
        self.assertEqual([rows[name].count("token not visible") for name in (marked, visible)], [2, 2])

    def test_other_languages_compare_only_first_tokens_with_first_tokens(self):
        for english, german in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(english=english, german=german):
                def mutate(document):
                    document["scenarios"].append(examples.scenario("ttft-chat", [700.0] * 5, language="de"))
                    for language, without_text in (("en", english), ("de", german)):
                        if without_text:
                            chat_series(document, language)["marks"] = ["token-not-visible"]

                cell = build_site.additional_cell(variant(examples.base_document, mutate=mutate))
                entry = re.search(r"<li><code>ttft-chat</code>(.*?)</li>", cell).group(1)
                self.assertIn("700 ms", entry)
                self.assertEqual("end of answer, no text" in entry, german)
                self.assertEqual("(-12.5 % vs. English)" in entry, not english and not german)
                self.assertEqual("vs. English" in entry, not english and not german)
                # Reading in German keeps its difference, although both series have the mark.
                self.assertIn("<code>prefill-512</code> 100.1 tok/s (-0.1 % vs. English)</li>", cell)

    def test_the_page_explains_the_label(self):
        legend = " ".join(" ".join(parse(build_site.LEGEND).text).split())
        self.assertIn("End of answer, no text", legend)
        explained = legend.split("End of answer, no text")[1]
        self.assertIn("at least one run", explained)  # the file does not say which run
        self.assertIn("never counts as best known", explained)

    def test_files_of_older_formats_stay_readable_and_say_what_is_known(self):
        def mark(document):
            chat_series(document)["marks"] = ["token-not-visible"]

        def add_chat(document):
            document["scenarios"].append(examples.scenario("ttft-chat", [700.0] * 5))
            for name in ("language", "sampling_preset"):
                del document["scenarios"][-1][name]

        old = self.add(variant(examples.legacy_format_0_3_document, "account-a", engine_hash="03", mutate=mark))
        oldest = self.add(variant(examples.legacy_format_0_2_document, "account-b", engine_hash="02", mutate=add_chat))
        plain = self.add(variant(examples.legacy_format_0_3_document, "account-c", engine_hash="03b"))
        rows = self.rows()
        self.assertIn("800 ms", rows[old])
        self.assertIn("end of answer, no text", rows[old])
        # Format 0.2 has no marks: nobody can tell whether text arrived.
        self.assertIn("700 ms", rows[oldest])
        self.assertIn("text or end of answer: not recorded", rows[oldest])
        for text in ("end of answer", "not recorded"):
            self.assertNotIn(text, rows[plain])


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


REPOSITORY = os.path.normpath(os.path.join(TOOLS, "..", ".."))
FIGURES = front.FIGURES_FILE.replace(os.sep, "/")
VERIFICATION = front.VERIFICATION_FILE.replace(os.sep, "/")


def source(name):
    with open(os.path.join(REPOSITORY, *name.split("/")), encoding="utf-8") as handle:
        return handle.read()


class Bars(HTMLParser):
    """The charts of a page: {title: [(classes, name, width, value)]}, and the dots of the accuracy chart."""

    def __init__(self):
        HTMLParser.__init__(self, convert_charrefs=True)
        self.charts, self.dots = {}, []
        self.title = self.field = self.item = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        name = attrs.get("class") or ""
        if tag in ("h2", "h3"):
            self.title, self.field = "", "title"
        elif tag == "li" and set(name.split()) & {"ranked", "calculated", "unranked", "missing", "measured", "computed"}:
            self.item = {"classes": set(name.split()), "name": "", "value": "", "none": "", "kind": ""}
        elif self.item is not None and tag == "rect":
            self.item["width"] = float(attrs["width"].rstrip("%"))
        elif self.item is not None and tag == "circle":
            self.item["at"] = float(attrs["cx"].rstrip("%"))
        elif self.item is not None and tag == "line" and name == "range":
            self.item["range"] = (float(attrs["x1"].rstrip("%")), float(attrs["x2"].rstrip("%")))
        elif self.item is not None and tag in ("span", "strong") and name in ("name", "value", "none", "kind"):
            self.field = name

    def handle_endtag(self, tag):
        if tag == "li" and self.item is not None:
            if "at" in self.item:
                self.dots.append(self.item)
            else:
                self.charts.setdefault(self.title, []).append(self.item)
            self.item = None
        if tag in ("h2", "h3", "li"):
            self.field = None

    def handle_data(self, data):
        if self.field == "title":
            self.title += data
        elif self.field is not None and self.item is not None:
            self.item[self.field] += data


class Charts(SiteCase):
    """The charts show what the two files say, or there is no page."""

    def setUp(self):
        SiteCase.setUp(self)
        self.texts = {name: source(name) for name in ("docs/comparison.md", "docs/accuracy.md")}

    def write(self):
        os.makedirs(os.path.join(self.repo, "docs"), exist_ok=True)
        for name, text in self.texts.items():
            with open(os.path.join(self.repo, *name.split("/")), "w", encoding="utf-8") as handle:
                handle.write(text)

    def page(self):
        self.write()
        status, output, page_text = self.build()
        self.assertEqual(status, 0, output)
        return page_text

    def bars(self):
        found = Bars()
        found.feed(self.page())
        return found

    def test_the_readme_repeats_no_table_of_the_documents(self):
        rows = [line for line in source("README.md").splitlines() if line.startswith("|") and re.search(r"\d", line)]
        self.assertEqual(len(rows), len(set(rows)))
        for name in ("docs/comparison.md", "docs/expected-speed.md"):
            self.assertEqual(set(rows) & set(source(name).splitlines()), set(), name)
        self.assertTrue(source("README.md").split("## How fast is it?", 1)[1].strip().startswith("**Calculated, not measured:**"))

    def test_no_first_word_is_not_ranked(self):
        # In this run faf returned no text. Its time is the end of the request.
        row, = (line for line in self.texts["docs/comparison.md"].splitlines()
                if line.startswith("| First word of a chat"))
        self.assertEqual(row.split("|")[5].strip(), "1,000 ‡")
        self.assertIn("1,000 ‡", self.page())
        for mode in ("light", "dark", "light-narrow", "dark-narrow"):
            self.assertIn("faf 1,000 not ranked", source("docs/images/speed-" + mode + ".svg"))

    def test_every_bar_has_the_value_of_the_table(self):
        # Read here in another way than front.py does it.
        lines = self.texts["docs/comparison.md"].split("\n")
        table = lines[lines.index(next(line for line in lines if line.startswith("| | MoE"))) :]
        columns = [cell.strip().replace("\\*", "*") for cell in table[0].split("|")[2:-1]]
        rows = {line.split("|")[1].strip(): [cell.strip() for cell in line.split("|")[2:-1]] for line in table[2:20]}
        charts = self.bars().charts
        self.assertEqual(len(charts), 11)  # seven tasks, three whole rounds, one pass
        for label, title, _ in front.SPEED_CHARTS:
            chart = {item["name"]: item for item in charts[title]}
            self.assertEqual(len(chart), len(columns), title)
            longest = max(float(re.sub(r"[^0-9.]", "", cell.split("(")[0])) for cell in rows[label] if cell != "–")
            for column, cell in zip(columns, rows[label]):
                item = chart[column.rstrip(" †*")]
                self.assertEqual("own" in item["classes"], column.startswith("MoE"), column)
                self.assertEqual("best" in item["classes"], cell.startswith("**"), column)
                if cell == "–":
                    self.assertEqual((item["none"], item["value"]), ("not measured", ""))
                    self.assertNotIn("width", item)
                    continue
                plain = cell.replace("**", "").split(" (")[0].replace(" ‡", "")
                marks = ("‡" if "‡" in cell else "") + "".join(mark for mark in "†*" if column.endswith(mark))
                self.assertEqual(item["value"], plain + marks, column)
                self.assertAlmostEqual(item["width"], 100 * float(re.sub(r"[^0-9.]", "", plain)) / longest, delta=0.01)
                self.assertEqual("ranked" in item["classes"], not marks, column)
            self.assertEqual(sum("best" in item["classes"] for item in chart.values()), 1)
            ranked = [item["width"] for item in charts[title] if "ranked" in item["classes"]]
            self.assertEqual(ranked, sorted(ranked, reverse=True))

    def test_every_dot_has_the_value_of_the_table(self):
        rows = [line for line in self.texts["docs/accuracy.md"].split("\n") if line.rstrip("*| ").endswith(("on a device", "on a CPU"))]
        rows = [[cell.strip(" *") for cell in line.split("|")[1:-1]] for line in rows if line.startswith("|")]
        dots = self.bars().dots
        self.assertEqual(len(dots), 13)
        self.assertEqual(len(dots), len(rows))
        scale = None
        for item, (name, value, _, kind) in zip(dots, rows):
            self.assertEqual(item["name"], name.replace("`", "").replace("*", ""))
            mean, low, high = re.findall(r"0\.\d+", value)
            self.assertEqual(item["value"], "%s%s to %s" % (mean, low, high))
            self.assertEqual(item["kind"], kind.replace("*", "").split()[0])
            self.assertIn(item["kind"], item["classes"])
            self.assertEqual("own" in item["classes"], name.startswith("MoE"))
            scale = scale or item["at"] / float(mean)
            for shown, number in zip((item["at"],) + item["range"], (mean, low, high)):
                self.assertAlmostEqual(shown / float(number), scale, delta=scale * 0.01)
        self.assertEqual({item["kind"] for item in dots if "own" in item["classes"]}, {"computed"})

    def refused(self, name, old, new, expected):
        self.assertIn(old, self.texts[name])
        kept = self.texts[name]
        self.texts[name] = kept.replace(old, new, 1)
        self.write()
        stream = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stream):
            status = build_site.main(["--repo", self.repo, "--out", self.out, "--now", NOW_TEXT])
        self.texts[name] = kept
        self.assertEqual(status, 2, old)
        self.assertFalse(os.path.exists(self.out), old)
        self.assertIn(expected, stream.getvalue())

    def test_a_table_that_looks_different_stops_the_build(self):
        for name, old, new, expected in (
            ("docs/comparison.md", "## Speed\n", "## Pace\n", "heading [Speed] once"),
            ("docs/comparison.md", "| Editing a file |", "| Changing a file |", "Editing a file"),
            ("docs/comparison.md", "| 107.0 | 128.7 | **159.8**", "| fast | 128.7 | **159.8**", "is no value"),
            ("docs/comparison.md", "**159.8**", "159.8", "one bold value, found 0"),
            ("docs/comparison.md", "| 107.0 | 128.7 | **159.8**", "| **107.0** | 128.7 | **159.8**", "found 2"),
            ("docs/comparison.md", "| **79.7** | 76.9 ‡", "| 79.7 | **76.9 ‡**", "not the highest ranked"),
            ("docs/comparison.md", "| 107.0 | 128.7 | **159.8**", "| 170.0 | 128.7 | **159.8**", "not the highest ranked"),
            ("docs/comparison.md", "| 107.0 | 128.7", "| ≈ 107.0 | 128.7", "calculated"),
            ("docs/comparison.md", "| 76.9 ‡ |", "| 76.9 § |", "is no value"),
            ("docs/comparison.md", "MoE 0.1.2 is not the fastest engine", "MoE is quick", "short version"),
            ("docs/comparison.md", "Nothing new in them has run on a device", "They were measured", "the status"),
            ("docs/accuracy.md", front.ACCURACY_HEADING, "## Something else", "strix"),
            ("docs/accuracy.md", "| Same best token | Measured or computed |", "| Same token | Measured or computed |", "other columns"),
            ("docs/accuracy.md", "0.0049 (0.0042 to 0.0057)", "0.0049", "not what the chart knows"),
            ("docs/accuracy.md", "0.0049 (0.0042 to 0.0057)", "0.0059 (0.0042 to 0.0057)", "outside its range"),
            ("docs/accuracy.md", "| 97.8 % | measured on a device |", "| 97.8 % | guessed |", "not what the chart knows"),
        ):
            with self.subTest(old=old, new=new):
                self.refused(name, old, new, expected)

    def test_accuracy_without_comparison_is_an_error(self):
        del self.texts["docs/comparison.md"]
        self.write()
        self.assertEqual(self.build()[0], 2)

    def test_values_with_markup_stay_text(self):
        self.texts["docs/accuracy.md"] = self.texts["docs/accuracy.md"].replace("| Gufo 0.44.0 |", "| <script>x</script> |")
        self.texts["docs/comparison.md"] = self.texts["docs/comparison.md"].replace("| Gufo |", "| <img src=x> |", 1).replace("| Gufo 0.46.0 |", "| <img src=x> 1 |")
        if FIGURES in self.texts:
            self.texts[FIGURES] = self.texts[FIGURES].replace('"Gufo 0.46.0"', '"<img src=x> 1"')
        page = parse(self.page())
        self.assertEqual(page.errors, [])
        self.assertEqual(page.tags.count("script"), 2)
        self.assertNotIn("img", page.tags)
        self.assertIn("<script>x</script>", " ".join(page.text))

    def test_the_statements_a_visitor_needs(self):
        text = " ".join(" ".join(parse(self.page()).text).split())
        self.assertIn("MoE is not the fastest engine", text)
        self.assertIn("Nothing new in 0.2.2 or later has ever run on a real device", text)
        self.assertIn("The last version with measured speed is 0.2.0", text)
        self.assertIn("computed on a CPU", text)
        self.assertIn("The current version is %s . Its speed is not measured." % front.VERSION, text)
        self.assertIn("This is about MoE 0.1.2, not about the current MoE %s." % front.VERSION, text)
        # The paragraph that moved up is on the page once.
        self.assertEqual(text.count("it was never alone in front"), 1)


class Forecast(Charts):
    """The forecast stands below the measured speed, apart from it, with whatever rows and columns it has."""

    TEXT = (
        "# Expected speed of 9.8.7\n\n> **Calculated, not measured.** No device\n> has run it.\n\nOne <machine>.\n\n"
        "| Tokens per second | Usual | Best |\n|---|---:|---:|\n| Writing | 4321 to 4322 | **5432** |\n\n"
        "## Several users\n\n| | Usual |\n|---|---:|\n| 2 users | no value |\n\n- [measured](comparison.md)\n- lower\n"
    )

    def setUp(self):
        Charts.setUp(self)
        self.texts["docs/expected-speed.md"] = self.TEXT

    def test_it_stands_apart_below_the_measured_speed(self):
        page_text = self.page()
        page = parse(page_text)
        self.assertEqual((page.errors, page.stack), ([], []))
        order = [page_text.index('id="%s"' % name) for name in ("speed", "expected", "accuracy", "comparison")]
        self.assertEqual(order, sorted(order))
        section = page_text[page_text.index('aria-labelledby="expected"') : page_text.index('aria-labelledby="accuracy"')]
        self.assertIn('<h2 id="expected">Expected speed of 9.8.7: calculated, not measured</h2>', section)
        self.assertIn('<p class="notice"><strong>Calculated, not measured.</strong> No device has run it.</p>', section)
        self.assertIn("One &lt;machine&gt;.", section)
        self.assertIn('<td class="num">4321 to 4322</td>', section)
        self.assertIn("<h3>Several users</h3>", section)
        self.assertIn('<td class="num">no value</td>', section)
        self.assertIn('href="%sdocs/comparison.md"' % front.DOCS_URL, section)
        # Its numbers are nowhere else, above all in no chart.
        for value in ("4321", "5432"):
            self.assertEqual((page_text.count(value), section.count(value)), (1, 1))
        self.assertEqual(page_text.count('href="#expected"'), 1)

    def test_a_forecast_that_is_not_marked_stops_the_build(self):
        for old, new, expected in (
            ("# Expected speed of 9.8.7", "# Expected speed", "of which version"),
            ("# Expected speed of 9.8.7", "# Speed of 9.8.7", "of which version"),
            ("> **Calculated, not measured.**", "> **Measured.**", "warning"),
            ("> **Calculated, not measured.** No device\n> has run it.\n\n", "", "warning"),
            ("| 4321 to 4322 |", "|", "different length"),
            ("- lower", "```\nx\n```", "block of code"),
        ):
            with self.subTest(old=old, new=new):
                self.refused("docs/expected-speed.md", old, new, expected)
        self.texts["docs/expected-speed.md"] = self.TEXT.replace("|", "/")
        self.write()
        self.assertEqual(self.build()[0], 2)

    def test_without_the_file_nothing_points_to_it(self):
        del self.texts["docs/expected-speed.md"]
        self.assertNotIn("#expected", self.page())


def page_section(page_text, name):
    """The HTML of the section with this heading."""
    return page_text.split('aria-labelledby="%s"' % name, 1)[1].split("</section>", 1)[0]


def html_rows(text):
    """The rows of all tables of a piece of HTML, as lists of plain cells."""
    rows = [re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, re.S) for row in re.findall(r"<tr>(.*?)</tr>", text, re.S)]
    return [[html.unescape(re.sub(r"<[^>]+>", "", cell)) for cell in row] for row in rows]


def markdown_rows(text):
    """The same for a piece of Markdown."""
    rows = [line.strip().strip("|").split("|") for line in text.splitlines() if line.startswith("|") and "---" not in line]
    return [[re.sub(r"\*\*|`", "", cell).strip() for cell in row] for row in rows]


class Checks(Charts):
    """The checks without a GPU stand in the README and, the same, on the page: apart from every speed."""

    HEADING = "## " + front.CHECKS_TITLE

    def setUp(self):
        Charts.setUp(self)
        for name in ("README.md", "docs/expected-speed.md", FIGURES, VERIFICATION):
            self.texts[name] = source(name)

    def test_page_and_readme_have_the_same_tables(self):
        page_text = self.page()
        readme = self.texts["README.md"]
        checks = markdown_rows(front.section(readme, self.HEADING, "README.md"))
        self.assertEqual(len(checks), 10)  # two headings, four starts, four simulations
        self.assertEqual(html_rows(page_section(page_text, "checks")), checks)
        forecast = markdown_rows(self.texts["docs/expected-speed.md"])
        self.assertEqual(html_rows(page_section(page_text, "expected")), forecast)

    def test_they_stand_apart_with_their_warning(self):
        page_text = self.page()
        order = [page_text.index('id="%s"' % name) for name in ("speed", "expected", "checks", "accuracy")]
        self.assertEqual(order, sorted(order))
        section = page_section(page_text, "checks")
        self.assertIn('<p class="notice"><strong>Nothing in this section ran on a GPU.</strong>', section)
        self.assertIn('href="%s"' % front.CHECKS_DETAILS, section)
        self.assertNotIn("tokens per second", section.lower())
        self.assertEqual(page_text.count('href="#checks"'), 2)  # the contents and the picture

    def test_a_number_that_is_not_in_the_reports_stops_the_build(self):
        for old, new, expected in (
            ("| 84.66 |", "| 98.66 |", "planned memory"),
            ("40,000 runs, 731,354 requests", "40,000 runs, 731,355 requests", "number of requests"),
            ("40,000 runs, 731,354 requests", "41,000 runs, 731,354 requests", "number of runs"),
            ("| 6,704 |", "| 6,708 |", "number of starts"),
            ("| 1,789, including 5 new |", "| 1,790, including 5 new |", "number of programs"),
            ("| 1,789, including 5 new |", "| 1,789, including 6 new |", "number of new"),
        ):
            with self.subTest(new=new):
                self.refused("README.md", old, new, expected)

    def test_checks_that_are_not_marked_stop_the_build(self):
        for old, new, expected in (
            (self.HEADING, "## Checked for 9.8.7, without a GPU", "once, found it 0"),
            ("> **Nothing in this section ran on a GPU.**", "> **All good.**", "warning"),
            ("### Simulations", "### Runs", "Simulations"),
            ("| 84.66 |", "|", "different length"),
            ("verification-%s.md" % front.VERSION, "verification.md", "details"),
        ):
            with self.subTest(old=old):
                self.refused("README.md", old, new, expected)

    def test_without_a_readme_nothing_points_to_them(self):
        del self.texts["README.md"]
        self.assertNotIn("#checks", self.page())


class Show(Charts):
    """The race, the newer versions, the feel of a speed and the pictures say what the files say."""

    def setUp(self):
        Charts.setUp(self)
        for name in ("README.md", "docs/expected-speed.md", FIGURES, VERIFICATION):
            self.texts[name] = source(name)

    def data(self):
        return json.loads(self.page().split('id="page-data">', 1)[1].split("</script>", 1)[0])

    def rows(self, heading):
        table = [line for line in self.texts["docs/comparison.md"].split(heading + "\n", 1)[1].split("\n## ", 1)[0].split("\n") if line.startswith("|")]
        cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in table]
        return cells[0][1:], {row[0]: row[1:] for row in cells[2:]}

    def test_the_race_has_the_values_of_the_tables(self):
        names, measured = self.rows("## Speed")
        later_names, later = self.rows("## Newer versions: calculated, not measured")
        races = self.data()["races"]
        self.assertEqual(len(races), 7)
        for race in races:
            row = dict(zip((name.replace("\\*", "*").rstrip(" *") for name in names), measured[race["row"]]))
            row.pop("MoE 0.2.0 †")
            expected = {name: re.sub(r"[*‡ ]", "", cell) for name, cell in row.items() if cell != "–"}
            self.assertEqual({lane["name"]: lane["text"] for lane in race["measured"]}, expected, race["row"])
            for lane in race["measured"]:
                self.assertEqual(lane["low"], float(lane["text"].replace(",", "")))
                self.assertEqual(bool(lane["mark"]), "‡" in row[lane["name"]] or lane["name"] == "Super Roc", lane["name"])
            if race["row"] not in later:
                self.assertEqual((race["newer"], race["row"]), ([], "2 users, together"))
                continue
            expected = {name: cell for name, cell in zip(later_names, later[race["row"]]) if cell != "–"}
            shown = {lane["name"]: (lane["text"] + " " + lane["mark"]).strip() for lane in race["newer"]}
            self.assertEqual(shown, expected, race["row"])
            # Loom has the same version as in December, and § is a value of an older version: those are no estimates.
            known = {name for name, cell in expected.items() if name == "Loom 0.3.0" or cell.endswith("§")}
            self.assertEqual({lane["name"] for lane in race["newer"] if not lane["about"]}, known, race["row"])
            self.assertEqual({lane["name"] for lane in race["newer"] if lane["limit"]}, {name for name, cell in expected.items() if "at least" in cell})

    def test_the_whole_rounds_are_measured_and_ours_stands_beside_them(self):
        names, rounds = self.rows("## Several users: the whole round")
        for race in self.data()["races"]:
            self.assertEqual("round" in race, "users" in race["row"])
            if "round" in race:
                row = rounds[race["row"].replace("together", "whole round")]
                expected = {name.replace("\\*", "").strip(): re.sub(r"[*‡ ]", "", cell) for name, cell in zip(names, row) if cell != "–"}
                self.assertEqual({lane["name"]: lane["text"] for lane in race["round"]}, expected)
        section = page_section(self.page(), "round")
        for text in ("92 to 104", "112 to 127", "120 to 154", "1,100 ms instead of 890", "1,810 ms instead of 900"):
            self.assertIn(text, section)
        # Our calculation is never a bar of these charts.
        self.assertNotIn(front.VERSION, "".join(re.findall(r"<li class.*?</li>", section)))

    def test_the_sentences_on_whole_rounds_follow_from_the_tables(self):
        text = front.joined(self.texts["docs/comparison.md"])
        value = lambda row, name: float(re.sub(r"[*‡ ]", "", dict(zip(*[row[0], row[1]]))[name]))  # noqa: E731
        names, rounds = self.rows("## Several users: the whole round")
        speed_names, speed = self.rows("## Speed")
        lead = lambda table, heads, label, name: round(100 * value((heads, table[label]), name) / value((heads, table[label]), "MoE 0.1.2") - 100)  # noqa: E731
        self.assertIn("%d %% ahead of MoE with four users and %d %% with eight. Over the whole round it is %d %% and %d %%. Loom's lead is real in both: %d %%" % (
            lead(speed, speed_names, "4 users, together", "Crucible"), lead(speed, speed_names, "8 users, together", "Crucible"),
            lead(rounds, names, "4 users, whole round", "Crucible"), lead(rounds, names, "8 users, whole round", "Crucible"),
            lead(rounds, names, "4 users, whole round", "Loom")), text)
        later_names, later = self.rows("## Newer versions: calculated, not measured")
        gain = lambda label: show.gain({label: [show.span(later[label][0], "", label)]}, label, value((speed_names, speed[label]), "MoE 0.1.2"))  # noqa: E731
        both = [gain(label).split(" to ") for label in ("Reasoning before prose, after 18k tokens", "Reasoning before code, after 18k tokens")]
        self.assertIn("0.3.3 should write %s to %s %% faster, edit files %s %%, and serve four people %s %% and eight people %s %% faster" % (
            min(one for one, _ in both), max(two for _, two in both), gain("Editing a file"), gain("4 users, together"), gain("8 users, together")), text)

    def test_our_own_engine_is_in_every_chart_of_newer_versions(self):
        section = page_section(self.page(), "newer")
        self.assertIn("<strong>Calculated, not measured.</strong>", section)
        self.assertEqual(section.count('<li class="own"'), 6)
        self.assertEqual(section.count("<h3>"), 6)

    def test_the_race_begins_with_the_newest_versions(self):
        section = page_section(self.page(), "race")
        self.assertIn("<strong>Calculated, not measured.</strong>", section)
        self.assertIn("MoE %s</span>" % front.VERSION, section)
        self.assertNotIn("MoE 0.1.2", section.split('<ol class="lanes', 1)[1].split("</ol>", 1)[0])
        self.assertIn("var task = 0, later = true", build_site.SCRIPT)
        self.assertIn("var share = 100", build_site.SCRIPT)
        # The order is that of the table: nothing calculated is ranked.
        names, _ = self.rows("## Newer versions: calculated, not measured")
        self.assertEqual(re.findall(r'class="who">([^<]+?)(?: <i>|</span>)', section), names)
        self.assertIn("Too close to call between ", build_site.SCRIPT)

    def test_an_older_version_has_the_value_we_measured(self):
        self.refused("docs/comparison.md", "| 140 to 191 | 107.0 § |", "| 140 to 191 | 97.0 § |", "not in the file")

    def test_newer_versions_start_from_a_measured_value(self):
        self.refused("docs/comparison.md", "| 67.8 | **71.4** | 63.5 ‡ | 67.1 | 61.4 |", "| 67.8 | **71.4** | 63.5 ‡ | 67.1 | – |", "no measured one")
        self.refused("docs/comparison.md", "| 72 to 76 | 81 to 84 |", "| 72 to 76 | 84 to 81 |", "not in the file")
        self.refused("docs/comparison.md", "| 72 to 76 | 81 to 84 |", "| 72 to 76 | much |", "not in the file")
        for cell, expected in (("84 to 81", "runs backwards"), ("much", "is no value"), ("at least 5 to 6", "runs backwards")):
            with self.assertRaisesRegex(validate.UsageError, expected):
                show.span(cell, "x", "y")

    def test_the_dial_goes_from_the_measurement_to_the_calculation(self):
        own, (_, later) = self.data()["own"], self.rows("## Newer versions: calculated, not measured")
        names, speed = self.rows("## Speed")
        for label, row in later.items():
            base = speed[label][names.index("MoE 0.1.2")].replace("*", "")
            self.assertEqual((own[label]["baseText"], own[label]["text"]), (base, row[0].split(" to ")[-1]), label)
            self.assertEqual(own[label]["low"], float(row[0].split(" to ")[0].replace(",", "")))
        self.assertEqual(self.data()["median"], 77)
        for label in ("Writing free English prose", "Writing free German prose", "Writing code"):
            self.assertIsNone(own[label]["base"])
            self.assertEqual((own[label]["baseText"], own[label]["expected"]), ("never measured", None))
        self.assertEqual([story.arrived(67.8, 76, 76, share) for share in (0, 77, 100)], ["68", "74", "76"])
        self.assertEqual(story.arrived(1454, 1710, 1800, 77), "1,650 to 1,720")
        # Both round halves up, from 1,000 on to tens; the script has the same rule.
        self.assertEqual([story.rounded(value) for value in (74.5, 999.4, 1005, 1614)], ["75", "999", "1,010", "1,610"])
        self.assertIn("value >= 1000 ? 10 : 1", build_site.SCRIPT)
        self.assertIn("Math.floor(value / step + 0.5) * step", build_site.SCRIPT)

    def test_every_row_of_the_forecast_is_on_the_page(self):
        table = front.only_table(self.texts["docs/expected-speed.md"], story.PART_HEADING, "x")[1]
        rows = html_rows(page_section(self.page(), "newer"))[1:]
        self.assertEqual(rows, [[label, base, full, "–" if expected == "no value" else expected] for label, base, _, full, expected in table])

    def test_a_number_that_was_not_calculated_stops_the_build(self):
        for name, old, new, expected in (
            ("docs/expected-speed.md", "| 67.8 | 74 | 76 | 74 |", "| 67.8 | 75 | 76 | 74 |", "is not 77 %"),
            ("docs/expected-speed.md", "| 67.8 | 74 | 76 | 74 |", "| 67.8 | 74 | 76 | 75 |", "not what was calculated"),
            ("docs/expected-speed.md", "| 178 (126 to 190) |", "| 179 (126 to 190) |", "not what was calculated"),
            ("docs/expected-speed.md", "| 178 (126 to 190) |", "| 178 (126 to 192) |", "not what was calculated"),
            ("docs/expected-speed.md", "| 1,810 (900 to 2,240) |", "| 1,710 (900 to 2,240) |", "not what was calculated"),
            ("docs/expected-speed.md", "| Middle estimates | 1,730 |", "| Middle estimates | 1,790 |", "not what was calculated"),
            ("docs/expected-speed.md", "gain was 77 %", "gain was 87 %", "older calculations"),
            ("docs/expected-speed.md", "| never measured | 65 to 72 | 65 to 72 | no value |", "| never measured | 65 to 72 | 65 to 72 | 70 |", "not what was calculated"),
            ("docs/comparison.md", "| 8 users, together | 126 to 178 |", "| 8 users, together | 126 to 188 |", "calculated for our own"),
            ("docs/comparison.md", "| 124 to 146 | 187 to 188 |", "| 124 to 146 | 185 to 188 |", "not in the file"),
            ("docs/comparison.md", "| 107.9 | 116.5 |", "| 107.9 | 115.5 |", "not what was measured"),
            ("docs/comparison.md", "| Crucible 0.52.0 | 85 | measured |", "| Crucible 0.52.0 | 95 | measured |", "times of a pass"),
            ("docs/comparison.md", "same tokens | 88 | calculated |", "same tokens | 88 | measured |", "nobody has measured"),
            ("docs/comparison.md", "7 gave more", "8 gave more", "do not add up"),
            (FIGURES, '"cell": "218 to 226"', '"cell": "238 to 246"', "not in the file"),
            (FIGURES, '"source": "https://', '"source": "a/private/', "no public address"),
            (FIGURES, '"version": "%s"' % front.VERSION, '"version": "9.8.7"', "another version"),
        ):
            with self.subTest(new=new):
                self.refused(name, old, new, expected)

    def test_without_the_file_of_the_numbers_there_is_no_page(self):
        del self.texts[FIGURES]
        self.write()
        self.assertEqual(self.build()[0], 2)

    def test_the_repairs_are_those_of_the_readme(self):
        self.refused("README.md", "| 0.3.0 |", "| 0.2.9 |", "no release before")
        self.refused("README.md", "Six faults stand out", "Seven faults stand out", "another number")
        rows = front.only_table(self.texts["README.md"], story.REPAIRS_HEADING, "README.md")[1]
        section = page_section(self.page(), "repairs")
        self.assertEqual((len(rows), section.count("<li data-who=")), (6, 6))
        self.assertIn("Six faults are gone. The oldest had been there since the first version.", section)
        for (_, _, since), shown in zip(rows, re.findall(r">since ([^<]+)</text>", section)):
            self.assertEqual(shown, since)
        found = {who for fault in story.faults(self.texts["README.md"]) for who in fault["concerns"]}
        self.assertEqual(found, set(range(-1, len(story.CONCERNS))))

    def test_the_fields_have_as_many_squares_as_the_table_says(self):
        section = page_section(self.page(), "proof")
        for field, count, lit in zip(re.findall(r'<svg class="field".*?</svg>', section), (1789, 732, 838), (5, 0, 0)):
            row = field.split('<g id="', 1)[1].split("</g>", 1)[0].count("<rect")
            rest = field.split("</defs>", 1)[1]
            self.assertEqual(rest.count("<use") * row + rest.count("<rect"), count)
            self.assertEqual(rest.split('class="lit">', 1)[1].count("<rect"), lit)
        self.assertEqual(section.split('class="score"', 1)[1].split("</svg>", 1)[0].count("<circle"), 54)

    def test_the_feel_has_the_rates_of_the_forecast(self):
        feel = self.data()["feel"]
        self.assertEqual([entry["name"] for entry in feel], ["English prose", "German prose", "Code", "Editing a file"])
        for entry, (label, _, _, _) in zip(feel, show.FEEL):
            row = next(line for line in self.texts["docs/expected-speed.md"].split("\n") if line.startswith("| %s |" % label))
            cells = [cell.strip() for cell in row.strip("|").split("|")]
            self.assertEqual([rate["text"] for rate in entry["rates"]], cells[2:5])
        self.assertIn("Calculated, not", page_section(self.page(), "feel"))

    def test_the_picture_of_the_memory_is_the_plan(self):
        _, rows = front.only_table(self.texts["README.md"], "### Planned memory", "README.md")
        planned = float(next(row for row in rows if row[0] == show.PLAN_ROW)[1])
        self.assertIn("%.1f GB for MoE" % planned, page_section(self.page(), "works"))

    def test_the_script_reaches_nothing_outside_the_page(self):
        for word in ("fetch(", "XMLHttpRequest", "localStorage", "cookie", "innerHTML", "eval(", "import(", "http://", "https://", "WebSocket"):
            self.assertNotIn(word, build_site.SCRIPT.replace("http://www.w3.org/2000/svg", ""))


class CurrentVersion(unittest.TestCase):
    """README, page and forecast are about the same version."""

    def test_the_saved_memory_is_the_difference(self):
        _, rows = front.only_table(source("README.md"), "### Planned memory", "README.md")
        for name, off, on, less in rows:
            self.assertAlmostEqual(float(off) - float(on), float(less), places=6, msg=name)

    def test_the_readme_names_it_and_says_that_it_is_not_measured(self):
        readme = source("README.md")
        self.assertIn("**Status: %s, early and not measured.**" % front.VERSION, readme)
        default = source("scripts/install.sh").split('DEFAULT_VERSION="', 1)[1].split('"', 1)[0]
        self.assertIn("# loads %s and checks it" % default, readme)

    def test_the_numbers_in_the_text_of_the_readme_are_those_of_the_documents(self):
        own, _ = show.dial(source("docs/comparison.md"), source("docs/expected-speed.md"))
        text, words = front.joined(source("README.md")), story.first_words(source("docs/expected-speed.md"))
        prose, eight = own["Reasoning before prose, after 18k tokens"], own["8 users, together"]
        self.assertIn("%s and not %s tokens per second before prose, %s and not %s for eight people" % (
            prose["expected"], prose["text"], eight["expected"], eight["text"]), text)
        rounds = story.own_rounds(source("docs/expected-speed.md"))
        self.assertIn("we calculate %s tokens per second with four people and %s with eight" % (rounds["4 users, whole round"], rounds["8 users, whole round"]), text)
        number = "{:,.0f}".format
        self.assertIn("%s instead of %s ms for the first word with four people, %s instead of %s with eight" % tuple(
            number(value) for users in (4, 8) for value in reversed(words[users]["first"])), text)

    def test_the_pictures_of_the_readme_exist_and_hold_the_numbers(self):
        readme = source("README.md")
        for name in sorted(set(re.findall(r"docs/images/([a-z-]+\.svg)", readme))):
            self.assertTrue(source("docs/images/" + name).startswith("<svg"), name)
        own, _ = show.dial(source("docs/comparison.md"), source("docs/expected-speed.md"))
        rounds = story.own_rounds(source("docs/expected-speed.md"))
        for mode in ("light", "dark", "light-narrow", "dark-narrow"):
            newer, whole = source("docs/images/newer-%s.svg" % mode), source("docs/images/round-%s.svg" % mode)
            for label, _ in show.NEWER_CHARTS:
                self.assertIn("MoE %s %s to %s" % (front.VERSION, own[label]["baseText"], own[label]["text"]), newer)
            for text in rounds.values():
                self.assertIn("calculated %s" % text, whole)
            for name, time, kind in story.pass_times(source("docs/comparison.md")):
                self.assertIn("%s %d %s." % (name, time, kind), source("docs/images/pass-%s.svg" % mode))

    def test_the_releases_are_those_of_the_changelog(self):
        found = re.findall(r"(?m)^## (\d\S+)$", source("CHANGELOG.md"))
        self.assertEqual(tuple(reversed(found)), story.RELEASES)

    def test_the_forecast_is_about_it(self):
        self.assertEqual(front.forecast_version(source("docs/expected-speed.md")), front.VERSION)


class FrontPage(SiteCase):
    """The page of this repository."""

    def setUp(self):
        SiteCase.setUp(self)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(build_site.main(["--out", self.out]), 0)
        with open(os.path.join(self.out, "index.html"), encoding="utf-8") as handle:
            self.text = handle.read()
        self.parsed = parse(self.text)

    def test_it_has_the_forecast(self):
        self.assertEqual(self.text.count('<h2 id="expected">'), 1)

    def test_it_has_the_checks(self):
        self.assertEqual(self.text.count('<h2 id="checks">'), 1)

    def test_it_has_the_charts_and_no_foreign_parts(self):
        found = Bars()
        found.feed(self.text)
        self.assertEqual((len(found.charts), len(found.dots) > 5), (11, True))
        self.assertEqual((self.parsed.errors, self.parsed.stack), ([], []))
        for tag in ("iframe", "img", "link", "object", "embed", "form", "input", "base", "image", "foreignobject"):
            self.assertNotIn(tag, self.parsed.tags)
        for tag, attrs in self.parsed.attributes:
            for name, value in attrs.items():
                self.assertFalse(name.startswith("on") or name in ("src", "srcset", "style", "action", "xlink:href"), name)
                if tag == "use":
                    self.assertTrue(name != "href" or value.startswith("#"))
        self.assertNotIn("url(", self.text)
        self.assertNotIn("@import", self.text)

    def test_the_policy_allows_only_the_style_of_the_page(self):
        style = self.text.split("<style>")[1].split("</style>")[0]
        digest = base64.b64encode(hashlib.sha256(style.encode("utf-8")).digest()).decode("ascii")
        policy = [attrs["content"] for tag, attrs in self.parsed.attributes if attrs.get("http-equiv")]
        script = self.text.split("<script>")[1].split("</script>")[0]
        allowed = base64.b64encode(hashlib.sha256(script.encode("utf-8")).digest()).decode("ascii")
        self.assertEqual(policy, ["default-src 'none'; style-src 'sha256-%s'; script-src 'sha256-%s'; base-uri 'none'; form-action 'none'"
                                  % (digest, allowed)])
        self.assertEqual(self.parsed.tags.count("script"), 2)  # the data and the script

    def test_links_inside_the_page_and_into_the_repository_lead_somewhere(self):
        ids = [attrs["id"] for _, attrs in self.parsed.attributes if "id" in attrs]
        self.assertEqual(len(ids), len(set(ids)))
        prefix = front.DOCS_URL
        for tag, attrs in self.parsed.attributes:
            address = attrs.get("href", "")
            if address.startswith("#"):
                self.assertIn(address[1:], ids)
            elif address.startswith(prefix):
                path = address[len(prefix) :].split("#")[0]
                self.assertTrue(os.path.exists(os.path.join(REPOSITORY, path)), path)

    def test_headings_go_down_one_step_at_a_time(self):
        levels = [int(tag[1]) for tag in self.parsed.tags if re.fullmatch("h[1-6]", tag)]
        self.assertEqual((levels[0], levels.count(1)), (1, 1))
        for before, after in zip(levels, levels[1:]):
            self.assertLessEqual(after, before + 1)

    def test_wide_tables_can_be_reached_with_the_keyboard(self):
        boxes = [attrs for _, attrs in self.parsed.attributes if attrs.get("class") == "scroll"]
        self.assertEqual(len(boxes), self.parsed.tags.count("table"))
        for attrs in boxes:
            self.assertEqual((attrs["tabindex"], attrs["role"]), ("0", "region"))
            self.assertTrue(attrs["aria-label"])

    def test_the_grid_is_the_model(self):
        blocks = json.loads(source("leaderboard/models/mistral5-nano.json"))
        found = {"experts": set(), "experts-per-token": set()}

        def walk(value):
            if isinstance(value, dict):
                if value.get("name") in found and "value" in value:
                    found[value["name"]].add(value["value"])
                value = list(value.values())
            if isinstance(value, list):
                for item in value:
                    walk(item)

        walk(blocks)
        self.assertEqual(found, {"experts": {front.EXPERTS}, "experts-per-token": {front.EXPERTS_PER_TOKEN}})
        self.assertEqual(front.GRID_COLUMNS * front.GRID_ROWS, front.EXPERTS)
        cells = [index for choice in front.choices() for index in choice]
        self.assertEqual((len(cells), len(set(cells))), (60, 60))
        self.assertIn("prefers-reduced-motion: reduce", self.text)

    def test_the_commands_exist(self):
        install = source("docs/install.md") + source("README.md")
        for line in [line for _, line in front.STEPS] + [front.SAFE_START]:
            script = re.match(r"(scripts/\S+)", line)
            if script:
                text = source(script.group(1))
                for option in re.findall(r"--[a-z-]+", line):
                    self.assertIn(option, text)
                self.assertIn(line, install)


class Colours(unittest.TestCase):
    @staticmethod
    def luminance(colour):
        parts = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        parts = [part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4 for part in parts]
        return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]

    def contrast(self, one, other):
        light, dark = sorted((self.luminance(one), self.luminance(other)), reverse=True)
        return (light + 0.05) / (dark + 0.05)

    def test_contrast_in_light_and_dark(self):
        themes = [dict(re.findall(r"--([a-z-]+): (#[0-9a-f]{6})", block))
                  for block in re.findall(r":root \{(.*?)\}", build_site.STYLE, re.S)]
        self.assertEqual(len(themes), 2)
        for theme in themes:
            for text in ("fg", "muted", "accent"):
                for ground in ("bg", "raise"):
                    self.assertGreaterEqual(self.contrast(theme[text], theme[ground]), 4.5, (text, ground, theme))
            self.assertGreaterEqual(self.contrast(theme["on-accent"], theme["accent"]), 4.5)
            for shape in ("bar", "accent"):
                self.assertGreaterEqual(self.contrast(theme[shape], theme["bg"]), 3.0, (shape, theme))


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

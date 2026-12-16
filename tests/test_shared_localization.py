import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import AsyncMock, patch

import polib

from core.message_vocabulary import match_message_vocabulary
from core.formats import FileKind, UnifiedEntry
from core.providers.gemini import GeminiTranslationProvider
from core.term_extraction import build_scoped_vocabulary_entries
from tasks import check_translations as check, extract_terms as extract, revise_translations as revise, translate


GLOSSARY = """open|ашу|verb|action
open|ашық|adjective|state
file|файл|noun|document
secret|UNRELATED|noun|excluded"""


class SharedLocalizationTests(TestCase):
    def test_indexed_responses_share_id_and_plural_handling(self):
        rows = [{"id": key, "action": "update", "text": "A\x00", "issues": [],
                 "plural_texts": ["a", "", "b"]} for key in [None, " ", True, 0, " 1 "]]
        for parse, field in [(translate.parse_response, "translations"),
                             (revise.parse_revision_response, "revisions"),
                             (check.parse_check_response, "results")]:
            with self.subTest(field=field):
                response = SimpleNamespace(parsed=None, text=json.dumps({field: rows}))
                results = parse(response)
                self.assertEqual(set(results), {"0", "1"})
                if field != "results":
                    self.assertEqual(results["0"].text, "A")
                    self.assertEqual(results["0"].plural_texts, ["a", "", "b"])

    def test_duplicate_ids_are_ambiguous_in_all_indexed_tasks(self):
        rows = [{"id": key, "text": str(i), "action": "update", "issues": []}
                for i, key in enumerate([0, "1", " 0 ", "0"])]
        rows[0]["issues"] = [{"code": "check.other", "message": "Wrong", "severity": "error"}]
        for parse, field in [(translate.parse_response, "translations"),
                             (revise.parse_revision_response, "revisions"),
                             (check.parse_check_response, "results")]:
            with self.subTest(field=field):
                self.assertEqual(set(parse({field: rows})), {"1"})

    def test_malformed_text_fields_exclude_the_whole_row(self):
        for parse, field in [(translate.parse_response, "translations"),
                             (revise.parse_revision_response, "revisions")]:
            for value in ({"value": "new"}, ["new"], 42, True):
                for bad in ({"text": value}, {"plural_texts": ["a", value]}):
                    with self.subTest(field=field, bad=bad):
                        row = {"id": "0", "action": "update", "text": "fallback", **bad}
                        self.assertEqual(parse({field: [row]}), {})
            for forms in ("abc", {}, 0, [None, None]):
                row = {"id": "0", "action": "update", "text": "fallback", "plural_texts": forms}
                self.assertEqual(parse({field: [row]}), {})

    def test_nullable_provider_fields_do_not_become_literal_none(self):
        issue = {"code": "check.other", "message": "Review", "severity": "warning",
                 "source_fragment": None, "translation_fragment": None, "suggested_translation": None}
        parsed = check.parse_check_response({"results": [{"id": "0", "issues": [issue]}]})["0"][0]
        self.assertEqual((parsed.source_fragment, parsed.translation_fragment, parsed.suggested_translation),
                         ("", "", ""))
        term = {"source_term": "File", "suggested_translation": "Файл", "reason": "noun", "example_source": None}
        terms = extract.parse_term_response({"terms": [term, {**term, "suggested_translation": None}]})
        self.assertEqual([t.example_source for t in terms], [""])
        keep = {"id": "0", "action": "keep", "text": None, "plural_texts": None}
        self.assertEqual(revise.parse_revision_response({"revisions": [keep]})["0"].action, "keep")

    def test_term_extraction_accepts_raw_json_like_other_tasks(self):
        payload = {"terms": [{"source_term": "open", "suggested_translation": "ашу", "reason": "verb"}]}
        expected = extract.parse_term_response(payload)
        self.assertEqual(len(expected), 1)
        self.assertEqual(extract.parse_term_response(json.dumps(payload)), expected)

    def test_all_tasks_match_only_source_and_keep_all_senses(self):
        entries = build_scoped_vocabulary_entries(GLOSSARY)
        entry = UnifiedEntry(FileKind.PO, "Open %(file)s", msgstr="secret", msgctxt="secret")
        expected = translate.build_translation_message_payload(entry, entries)["relevant_vocabulary"]
        self.assertEqual([hint["target_term"] for hint in expected], ["ашу", "ашық"])
        common = dict(source_lang="en", target_lang="kk", vocabulary=entries)
        payloads = [
            translate.build_translation_request_payload(
                {"0": translate.build_prompt_message_payload(entry)}, translation_rules="R", **common),
            check.build_check_request_payload({"0": check.build_check_message_payload(entry)}, translation_rules="R", **common),
            revise.build_revision_request_payload(
                {"0": revise.build_review_message_payload(revise.build_review_item(entry))},
                instruction="secret", translation_rules="R", **common),
            extract.build_term_request_payload({"0": {"source": entry.msgid}}, mode="all", max_terms_per_batch=10, **common),
        ]
        for payload in payloads:
            self.assertNotIn("vocabulary", payload)
            self.assertNotIn("UNRELATED", str(payload))
            self.assertEqual(payload["relevant_vocabulary"], expected)
            message = (payload.get("items") or payload["messages"])["0"]
            self.assertNotIn("relevant_vocabulary", message)
        fallback = check.build_check_prompt({"0": {"source": "Open"}}, "en", "kk", GLOSSARY, "R")
        self.assertNotIn('"vocabulary":', fallback)
        self.assertNotIn("UNRELATED", fallback)
        self.assertIn("ашу", fallback)

    def test_batch_hints_omit_ids_and_keep_alternative_senses_across_tasks(self):
        messages = {"2": {"source": "Open file", "context": "Menu"},
                    "5": {"source": "Open", "context": "Connection status"},
                    "8": {"source": "Other"}}
        glossary = GLOSSARY + "\nopen file|document action|verb|menu"
        common = dict(messages=messages, source_lang="en", target_lang="kk", vocabulary=glossary)
        payloads = [
            translate.build_translation_request_payload(**common),
            check.build_check_request_payload(**common, translation_rules=None),
            revise.build_revision_request_payload(**common, instruction="Test", translation_rules=None),
            extract.build_term_request_payload(**common, mode="all", max_terms_per_batch=5),
        ]
        for payload in payloads:
            hints = payload["relevant_vocabulary"]
            self.assertEqual([h["source_term"] for h in hints], ["file", "open", "open", "open file"])
            self.assertTrue(all("message_ids" not in h for h in hints))
            self.assertEqual({h["part_of_speech"] for h in hints if h["source_term"] == "open"},
                             {"verb", "adjective"})
            self.assertEqual(payload.get("messages", payload.get("items")), messages)
        prompt = translate.build_prompt(**common, force_non_empty=True)
        self.assertEqual(prompt, translate.build_translation_request_contents(
            **common, force_non_empty=True, provider=None))
        self.assertIn("document action", prompt)
        self.assertNotIn("message_ids", prompt)
        self.assertNotIn("UNRELATED", prompt)

    def test_batch_hints_are_independent_of_message_numbering(self):
        batch = {"3": {"source": "Open"}, "7": {"source": "Open file"}}
        payload = translate.build_translation_request_payload(batch, "en", "kk", vocabulary=GLOSSARY)
        renumbered = {"0": batch["7"], "1": batch["3"]}
        other = translate.build_translation_request_payload(renumbered, "en", "kk", vocabulary=GLOSSARY)
        self.assertEqual(payload["relevant_vocabulary"], other["relevant_vocabulary"])
        self.assertEqual(payload["messages"], batch)
        empty = translate.build_translation_request_payload(
            {"1": {"source": "Other"}}, "en", "kk", vocabulary=GLOSSARY)
        self.assertNotIn("relevant_vocabulary", empty)

    def test_check_and_revision_share_plural_validation(self):
        entry = UnifiedEntry(FileKind.PO, "One file", msgid_plural="<b>%d</b> files",
                             msgstr_plural={0: "<b>%d</b> файл"})
        self.assertEqual(check.build_deterministic_issues(entry), [])
        item = revise.build_review_item(entry)
        payload = revise.build_review_message_payload(item)
        self.assertEqual(payload["source_plural"], entry.msgid_plural)
        self.assertEqual(payload["plural_slots"], ["0"])
        for text in ["Файл", "%d файл", "<b>Файл</b>"]:
            result = revise.RevisionResult(action="update", plural_texts=[text])
            self.assertFalse(revise.apply_revision_to_item(item, result))
            self.assertEqual(entry.msgstr_plural, {0: "<b>%d</b> файл"})
            self.assertEqual(result.issues[0].origin, "deterministic")
        entry.msgstr_plural[0] = "<b>Файл</b>"
        self.assertEqual(check.build_deterministic_issues(entry)[0].code, "check.placeholder")

    def test_revision_rejects_incomplete_slots_and_damaged_paired_source(self):
        entry = UnifiedEntry(FileKind.PO, "File", msgid_plural="Files", msgstr_plural={0: "a", 1: "b", 2: "c"})
        result = revise.parse_revision_response({"revisions": [
            {"id": "0", "action": "update", "plural_texts": ["d", "", "f"]}]})["0"]
        self.assertFalse(revise.apply_revision_to_item(revise.build_review_item(entry), result))
        self.assertEqual(entry.msgstr_plural, {0: "a", 1: "b", 2: "c"})
        item = revise.build_review_item(UnifiedEntry(FileKind.TXT, "key", msgstr="old"))
        item.source_text = "Open %s"
        self.assertFalse(revise.apply_revision_to_item(item, revise.RevisionResult(action="update", text="Ашу")))
        self.assertTrue(revise.apply_revision_to_item(item, revise.RevisionResult(action="update", text="%s ашу")))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "input.po"
        po = polib.POFile()
        po.append(polib.POEntry(msgid="Open", msgstr="Ашу"))
        po.append(polib.POEntry(msgid="File", msgstr="Файл"))
        po.save(str(self.path))
        self.context = SimpleNamespace(provider=GeminiTranslationProvider(), client=object(),
            resources=SimpleNamespace(glossary_text=GLOSSARY, glossary_source="test", glossary_pairs=[],
                                      project_rules="R", rules_source="test"))

    def run_revision(self, *responses):
        calls = AsyncMock(side_effect=responses)
        with patch.object(revise, "build_task_runtime_context", return_value=self.context), \
                patch.object(GeminiTranslationProvider, "generate_with_retry", calls), patch("builtins.print") as log:
            revise.main([str(self.path), "--target-lang", "kk", "--instruction", "Test", "--in-place"])
        self.assertEqual(calls.await_count, len(responses))
        return calls, [call.args[0] for call in log.call_args_list if call.args]

    def test_revision_never_stages_through_a_translation_output(self):
        sibling = self.path.with_suffix(".ai-translated.po")
        sibling.write_bytes(b"previous translation")
        bundle = revise.load_review_bundle(str(self.path))
        bundle.items[0].entry.msgstr = "New"
        custom = self.path.with_name("custom.po")
        for destination in (None, custom, self.path):
            bundle.save_callback(str(destination) if destination else None)
            saved = destination or self.path.with_name("input-revised.po")
            self.assertEqual(polib.pofile(str(saved))[0].msgstr, "New")
            self.assertEqual(sibling.read_bytes(), b"previous translation")

    def test_failed_revision_save_preserves_in_place_input(self):
        original = self.path.read_bytes()
        bundle = revise.load_review_bundle(str(self.path))

        def fail_after_write(path):
            Path(path).write_bytes(b"partial")
            raise OSError("failed to save")

        bundle.write_file = fail_after_write
        with self.assertRaisesRegex(OSError, "failed to save"):
            bundle.save_callback(str(self.path))
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_singular_revision_requires_text_on_both_attempts(self):
        invalid = {"id": "0", "action": "update", "text": None, "plural_texts": ["Wrong"]}
        first = {"revisions": [invalid, {"id": "1", "action": "keep"}]}
        calls, lines = self.run_revision(first, {"revisions": [invalid]})
        retry = calls.await_args.kwargs["contents"][0].parts[1].function_response.response
        self.assertEqual(list(retry["items"]), ["0"])
        self.assertIn("Unreviewed entries: 1", lines)
        self.assertNotIn("No changes were needed.", lines)
        self.assertEqual(polib.pofile(str(self.path))[0].msgstr, "Ашу")
        self.run_revision(first, {"revisions": [{"id": "0", "action": "update", "text": "New"}]})
        self.assertEqual(polib.pofile(str(self.path))[0].msgstr, "New")

    def test_unresolved_decisions_are_not_counted_as_reviewed(self):
        for retry in ({"revisions": []}, RuntimeError("offline")):
            with self.subTest(retry=retry):
                _, lines = self.run_revision({"revisions": [{"id": "0", "action": "keep"}]}, retry)
                self.assertIn("Reviewed entries: 1", lines)
                self.assertIn("Unreviewed entries: 1", lines)
                self.assertNotIn("No changes were needed.", lines)

    def test_duplicate_retry_cannot_change_entry_or_hide_partial_revision(self):
        update = {"id": "0", "action": "update", "text": "New"}
        duplicate = [{"id": "1", "action": "keep"}, {**update, "id": 1}]
        calls, lines = self.run_revision({"revisions": [update, *duplicate]}, {"revisions": duplicate})
        retry = calls.await_args.kwargs["contents"][0].parts[1].function_response.response
        self.assertEqual(list(retry["items"]), ["1"])
        self.assertIn("Reviewed entries: 1", lines)
        self.assertIn("Unreviewed entries: 1", lines)
        self.assertNotIn("Revision complete.", lines)
        self.assertEqual([e.msgstr for e in polib.pofile(str(self.path))], ["New", "Файл"])

    def test_invalid_text_retries_only_bad_decision(self):
        calls, lines = self.run_revision(
            {"revisions": [{"id": "0", "action": "update", "text": {"value": "bad"}},
                           {"id": "1", "action": "keep"}]},
            {"revisions": [{"id": "0", "action": "update", "text": "Correct"}]})
        retry = calls.await_args.kwargs["contents"][0].parts[1].function_response.response
        self.assertEqual(list(retry["items"]), ["0"])
        self.assertIn("Reviewed entries: 2", lines)
        self.assertEqual(polib.pofile(str(self.path))[0].msgstr, "Correct")

    def test_multi_slot_revision_requires_all_forms_even_when_another_edit_is_saved(self):
        po = polib.pofile(str(self.path))
        po[1].msgid_plural = "Files"
        po[1].msgstr = ""
        po[1].msgstr_plural = {0: "One", 1: "Many"}
        po.save(str(self.path))
        _, lines = self.run_revision({"revisions": [
            {"id": "0", "action": "update", "text": "Changed"},
            {"id": "1", "action": "update", "text": "Single", "plural_texts": None}]})
        self.assertIn("Entries with revision issues: 1", lines)
        saved = polib.pofile(str(self.path))
        self.assertEqual(saved[0].msgstr, "Changed")
        self.assertEqual(saved[1].msgstr_plural, {0: "One", 1: "Many"})
        self.run_revision({"revisions": [
            {"id": "0", "action": "keep"},
            {"id": "1", "action": "update", "plural_texts": ["New one", "New many"]}]})
        self.assertEqual(polib.pofile(str(self.path))[1].msgstr_plural, {0: "New one", 1: "New many"})

    def test_revision_retry_keeps_only_missing_item_and_its_hints(self):
        calls = AsyncMock(side_effect=[
            {"revisions": [{"id": "0", "action": "keep"}]},
            {"revisions": [{"id": "1", "action": "keep"}, {"id": "0", "action": "update", "text": "wrong"}]},
        ])
        with patch("core.message_vocabulary.match_message_vocabulary", wraps=match_message_vocabulary) as match, \
                patch.object(revise, "build_task_runtime_context", return_value=self.context), \
                patch.object(GeminiTranslationProvider, "generate_with_retry", calls), patch("builtins.print") as log:
            revise.main([str(self.path), "--target-lang", "kk", "--instruction", "Test", "--dry-run"])
        self.assertEqual(match.call_count, 2)
        log.assert_any_call("Changed entries: 0")
        first, retry = [c.kwargs["contents"][0].parts[1].function_response.response for c in calls.await_args_list]
        self.assertNotIn("vocabulary", retry)
        self.assertEqual(retry["items"], {"1": first["items"]["1"]})
        self.assertNotIn("relevant_vocabulary", retry["items"]["1"])
        self.assertEqual(first["relevant_vocabulary"][0], retry["relevant_vocabulary"][0])
        self.assertNotIn("message_ids", retry["relevant_vocabulary"][0])
        self.assertEqual([h["source_term"] for h in retry["relevant_vocabulary"]], ["file"])

    def test_missing_mode_excludes_known_terms_even_without_a_message_match(self):
        response = {"terms": [{"source_term": term, "suggested_translation": "test", "reason": "noun"}
                              for term in ("Secret", "Files", "new term")]}
        out = self.path.with_suffix(".json")
        for mode, expected in [("missing", {"new term"}), ("all", {"Secret", "Files", "new term"})]:
            calls = AsyncMock(return_value=response)
            with patch.object(extract, "build_task_runtime_context", return_value=self.context), \
                    patch.object(GeminiTranslationProvider, "generate_with_retry", calls), patch("builtins.print"):
                extract.main([str(self.path), "--target-lang", "kk", "--mode", mode, "--out-format", "json",
                              "--out", str(out)])
            payload = calls.await_args.kwargs["contents"][0].parts[1].function_response.response
            self.assertNotIn("vocabulary", payload)
            self.assertNotIn("UNRELATED", str(payload))
            self.assertEqual({t["source_term"] for t in json.loads(out.read_text(encoding="utf8"))["terms"]}, expected)

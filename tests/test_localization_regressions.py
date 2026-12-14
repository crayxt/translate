import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import polib

from core.providers.gemini import GeminiTranslationProvider
from core.review_common import build_target_script_guidance
from core.task_resources import load_task_resource_context
from core.term_extraction import build_scoped_vocabulary_entries
from scripts.po_to_tmx import po_to_tmx
from scripts.pontoon_html_to_po import convert
from tasks import check_translations as check, extract_terms as extract, revise_translations as revise


class LocalizationRegressions(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def check_report(self, retry):
        path = self.root / "in.po"
        out = self.root / "report.json"
        po = polib.POFile()
        po.append(polib.POEntry(msgid="File", msgstr="Файл"))
        po.append(polib.POEntry(msgid="Delete", msgstr="Сақтау"))
        po.save(str(path))
        provider = GeminiTranslationProvider()
        ctx = SimpleNamespace(provider=provider, client=None, resources=load_task_resource_context(
            target_lang="kk", include_rules=False, include_glossary=False))
        request = AsyncMock(side_effect=[{"results": [{"id": "0", "issues": []}]}, retry])
        with patch.object(check, "build_task_runtime_context", return_value=ctx), \
                patch.object(GeminiTranslationProvider, "generate_with_retry", request), patch("builtins.print"):
            check.main([str(path), "--target-lang", "kk", "--out", str(out)])
        self.assertEqual(request.await_count, 2)
        payload = request.await_args.kwargs["contents"][0].parts[1].function_response.response
        self.assertEqual(list(payload["messages"]), ["1"])
        return json.loads(out.read_text(encoding="utf8"))

    def test_missing_qa_result_cannot_be_clean(self):
        for retry in ({"results": []}, {"results": [{"id": "1"}]}, RuntimeError("offline")):
            with self.subTest(retry=retry):
                report = self.check_report(retry)
                self.assertEqual(report["unreviewed_entries"], 1)
                self.assertEqual(report["model_reviewed_entries"], 1)
                self.assertEqual(report["clean_entries"], 1)
                self.assertEqual(report["results"][0]["verdict"], "unreviewed")
                self.assertEqual(report["results"][0]["entry_index"], 1)

    def test_qa_retry_restores_missing_result_without_overwriting_previous(self):
        issue = {"code": "check.meaning", "message": "Wrong action", "severity": "error"}
        report = self.check_report({"results": [{"id": key, "issues": [issue]} for key in ("0", "1")]})
        self.assertEqual(report["unreviewed_entries"], 0)
        self.assertEqual(report["clean_entries"], 1)
        self.assertEqual([row["entry_index"] for row in report["results"]], [1])

    def test_paired_markup_repair_survives_save_and_reload(self):
        for ext in ("strings", "resx"):
            with self.subTest(ext=ext):
                source = self.root / ("en." + ext)
                target = self.root / ("kk." + ext)
                for path, text in [(source, "Open <b>File</b>"), (target, "Файлды ашу")]:
                    if ext == "strings":
                        data = f'"key" = "{text}";'
                    else:
                        data = f'<root><data name="key"><value>{escape(text)}</value></data></root>'
                    path.write_text(data, encoding="utf8")
                bundle = revise.load_review_bundle(str(target), source_file=str(source))
                repaired = "<b>Файлды</b> ашу"
                self.assertTrue(revise.apply_revision_to_item(
                    bundle.items[0], revise.RevisionResult(action="update", text=repaired)))
                bundle.save_callback()
                reread = revise.load_review_bundle(bundle.generated_output_path, source_file=str(source))
                self.assertEqual(reread.items[0].current_text, repaired)

    def test_missing_po_keeps_variants_and_comments(self):
        original = polib.POFile()
        original.metadata = {"Language": "kk", "X-Project": "sample"}
        for context, text in [("apply changes", "қолдану"), ("implement a method", "іске асыру")]:
            original.append(polib.POEntry(msgid="apply", msgctxt=context, msgstr=text,
                                          comment="POS: verb", tcomment="reviewed"))
        base = self.root / "terms.po"
        original.save(str(base))
        source = self.root / "input.txt"
        source.write_text("Apply settings", encoding="utf8")
        out = self.root / "merged.po"
        request = AsyncMock(return_value={"terms": [
            {"source_term": "setting", "suggested_translation": "баптау", "reason": "UI"}]})
        with patch.object(GeminiTranslationProvider, "create_client_from_env", return_value=object()), \
                patch.object(GeminiTranslationProvider, "generate_with_retry", request), patch("builtins.print"):
            extract.main([str(source), "--target-lang", "kk", "--glossary", str(base),
                          "--mode", "missing", "--out", str(out)])
        merged = polib.pofile(str(out))
        self.assertEqual(merged.metadata["X-Project"], "sample")
        self.assertEqual(merged[:2], list(original))
        self.assertEqual(merged[2].msgid, "setting")
        self.assertIn("fuzzy", merged[2].flags)
        self.assertEqual(len(polib.pofile(str(base))), 2)

    def test_missing_terms_use_whole_term_matching(self):
        vocabulary = build_scoped_vocabulary_entries("child|бала\nsave|сақтау\ncategory|санат")
        terms = [extract.TermCandidate(t, "x", "y", "z")
                 for t in ["Children", "SAVE", "Categories", "Save as", "Child process"]]
        self.assertEqual(extract.filter_missing_terms(terms, vocabulary), terms[-2:])

    def test_extract_preserves_case_sensitive_all_caps_terms(self):
        vocabulary = build_scoped_vocabulary_entries("PIN|PIN\nRAM|ЖЖҚ\nIT|IT\nUS|АҚШ")
        candidates = [extract.TermCandidate(t, "x", "reason", "") for t in ("PIN", "pin", "RAM", "ram", "IT", "it", "US", "us")]
        merged = extract.merge_term_candidates(candidates)
        self.assertEqual([c.source_term for c in merged], ["PIN", "pin", "RAM", "ram", "IT", "it", "US", "us"])
        missing = extract.filter_missing_terms(merged, vocabulary)
        self.assertEqual([c.source_term for c in missing], ["pin", "ram", "it", "us"])

        out = self.root / "case_sensitive.po"
        base = polib.POFile()
        base.append(polib.POEntry(msgid="PIN", msgstr="PIN"))
        extract.save_terms_as_po([extract.TermCandidate("pin", "бекіту", "verb", "")], str(out), "en", "kk", base_catalog=base)
        saved = polib.pofile(str(out))
        self.assertEqual([e.msgid for e in saved], ["PIN", "pin"])

    def test_malformed_non_string_extract_and_check_fields_are_rejected(self):
        terms = extract.parse_term_response({"terms": [
            {"source_term": "Save", "suggested_translation": {"text": "Сақтау"}, "reason": "verb"},
            {"source_term": ["Open"], "suggested_translation": "Ашу", "reason": "verb"},
            {"source_term": "Close", "suggested_translation": "Жабу", "reason": "verb", "example_source": 123},
            {"source_term": "File", "suggested_translation": "Файл", "reason": "noun"},
        ]})
        self.assertEqual([t.source_term for t in terms], ["File"])

        parsed = check.parse_check_response({"results": [
            {"id": "0", "issues": [{"code": "check.meaning", "message": {}, "severity": "error"}]},
            {"id": "1", "issues": [{"code": "check.meaning", "message": "Wrong", "severity": "error"}]},
        ]})
        self.assertEqual(set(parsed), {"1"})

    def test_regional_and_script_resources(self):
        base = load_task_resource_context(target_lang="kk")
        self.assertTrue(base.glossary_text and base.project_rules)
        for lang in ("kk-KZ", "kk_KZ", "kk-Cyrl-KZ"):
            ctx = load_task_resource_context(target_lang=lang)
            self.assertEqual(ctx.rules_path, base.rules_path)
            self.assertEqual(ctx.glossary_path, base.glossary_path)
        ctx = load_task_resource_context(target_lang="kk-Latn-KZ")
        self.assertIsNone(ctx.rules_path)
        self.assertIsNone(ctx.glossary_path)
        self.assertNotIn("Cyrillic", build_target_script_guidance("kk-Latn-KZ"))

    def test_pontoon_multiline_and_selector(self):
        blocks = ["title = Hello\n    world\n    .label = First\n        second",
                  "count = { $num ->\n    [one] One\n        item\n   *[other] { $num } items\n}"]
        source, out = self.root / "in.html", self.root / "out.po"
        source.write_text("".join(
            f'<li class="entity active" aria-label="Select &quot;\u2068{escape(block)}\u2069&quot; for translation."></li>'
            for block in blocks), encoding="utf8")
        self.assertEqual(convert(source, out), 4)
        self.assertEqual({e.msgctxt: e.msgid for e in polib.pofile(str(out))}, {
            "title": "Hello\nworld", "title.label": "First\nsecond",
            "count[one]": "One\nitem", "count[other]": "{ $num } items",
        })

    def test_literal_brackets_in_pontoon_labels_are_preserved(self):
        source, out = self.root / "labels.html", self.root / "labels.po"
        block = "label = [Beta] Preview\n    .title = [OK] File saved"
        source.write_text(
            f'<li class="entity" aria-label="Select &quot;\u2068{escape(block)}\u2069&quot; for translation."></li>',
            encoding="utf8")
        self.assertEqual(convert(source, out), 2)
        self.assertEqual({e.msgctxt: e.msgid for e in polib.pofile(str(out))},
                         {"label": "[Beta] Preview", "label.title": "[OK] File saved"})

    def test_tmx_first_of_multiple_slots_can_use_counted_source(self):
        po = polib.POFile()
        po.append(polib.POEntry(msgid="One file", msgid_plural="%d files",
                                msgstr_plural={0: "%d файл", 1: "%d файлдар"}))
        path = self.root / "counted.tmx"
        self.assertEqual(po_to_tmx(po, path, "en", "kk"), 2)
        self.assertEqual([node.find("tuv/seg").text for node in ET.parse(path).findall("./body/tu")],
                         ["%d files", "%d files"])

    def test_tmx_one_slot_uses_counted_source(self):
        po = polib.POFile()
        po.append(polib.POEntry(msgid="One file", msgid_plural="%d files", msgstr_plural={0: "%d файл"}))
        po.append(polib.POEntry(msgid="One page", msgid_plural="%d pages", msgstr_plural={0: "Бір бет", 1: "%d бет"}))
        path = self.root / "out.tmx"
        self.assertEqual(po_to_tmx(po, path, "en", "kk"), 3)
        self.assertEqual([node.find("tuv/seg").text for node in ET.parse(path).findall("./body/tu")],
                         ["%d files", "One page", "%d pages"])

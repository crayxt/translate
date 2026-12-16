import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

import polib

from tasks import translate


class TranslationChecks(unittest.TestCase):
    def test_rejects_damaged_structure_without_overwriting(self):
        for source, candidate in [
            ("E&xit", "Шығу"), ("Drag&Drop", "Сүйреп апарып &тастау"),
            ("Open %s", "Ашу"), ("%s %d", "%d %s"), ("%s %s", "%s"),
            ("%(file)s", "%(name)s"), ("%1$s", "%1$d"), ("{ $name }", "{name}"),
            (" %s ", "%s"), ("Save\tAs", "Сақтау"), ("&Open", "Ашу"),
            ("_Open", "&Ашу"), ("O_pen", "Ашу"), (r"A\nB", "AB"), ("A &amp; B", "A & B"),
            ("%.2f", "%.1f"), ("%n files", "Файлдар"), ("{0}", "{1}"),
        ]:
            with self.subTest(source=source, candidate=candidate):
                entry = polib.POEntry(msgid=source, msgstr="original")
                self.assertFalse(translate.apply_translation_to_entry(
                    entry, translate.TranslationResult(text=candidate)))
                self.assertEqual(entry.msgstr, "original")

    def test_valid_reordering_and_mnemonics(self):
        for source, candidate in [
            ("%1$s %2$d", "%2$d %1$s"), ("%(a)s %(b)s", "%(b)s %(a)s"),
            ("{name} %1", "%1 {name}"), ("&Apply", "Қ&олдану"),
            ("_Apply", "Қ_олдану"), ("Save && exit", "Сақтау && шығу"),
            ("Search && Replace", "Іздеу және ауыстыру"),
            ("&quot;%s&quot;", "«%s»"),
            ("E&xit", "Ш&ығу"), ("&Open", "&Ашу"), ("O_pen", "А_шу"),
            ("Search & Replace", "Іздеу және ауыстыру"), ("Save&Close", "Сақтау және жабу"),
            ("AT&T", "AT&T"), ("file_name", "file_name"),
            ("Q&A", "Сұрақ-жауап"), ("B&W", "Ақ-қара"),
            ("%a, %d %b", "%d %b, %a"),
            ("100% complete", "100% аяқталды"), ("A\nB", r"A\nB"),
        ]:
            with self.subTest(source=source):
                self.assertTrue(translate.apply_translation_to_entry(
                    polib.POEntry(msgid=source), translate.TranslationResult(text=candidate)))

    def test_drag_and_drop_uses_glossary_phrase_without_mnemonic_retry(self):
        from core.translation_checks import vocabulary_source
        from tasks.check_translations import build_deterministic_issues

        for source in ("Drag&Drop", "drag&drop", "DRAG&DROP"):
            with self.subTest(source=source):
                self.assertEqual(vocabulary_source(source).lower(), "drag and drop")
                entry = polib.POEntry(msgid=source, msgctxt="main0503.xhp hd_id3155123 help.text")
                result = translate.TranslationResult(text="Сүйреп апарып тастау")
                self.assertEqual(list(translate.translation_retries(
                    [Mock(entry=entry)], {"0": {"source": source}}, {"0": result})), [])
                self.assertTrue(translate.apply_translation_to_entry(entry, result))
                self.assertFalse(list(build_deterministic_issues(entry)))

    def test_plural_slot_zero_accepts_plural_placeholders_for_one_and_three_forms(self):
        one_form = polib.POEntry(msgid="One file", msgid_plural="%d files", msgstr_plural={0: ""})
        self.assertTrue(translate.apply_translation_to_entry(
            one_form, translate.TranslationResult(plural_texts=["%d файл"])))
        self.assertEqual(one_form.msgstr_plural, {0: "%d файл"})

        three_forms = polib.POEntry(msgid="One file", msgid_plural="%d files", msgstr_plural={0: "", 1: "", 2: ""})
        self.assertTrue(translate.apply_translation_to_entry(
            three_forms, translate.TranslationResult(plural_texts=["%d файл", "%d файла", "%d файлов"])))
        self.assertEqual(three_forms.msgstr_plural, {0: "%d файл", 1: "%d файла", 2: "%d файлов"})

    def test_plural_rejection_is_atomic(self):
        entry = polib.POEntry(msgid="One file", msgid_plural="%d files", msgstr_plural={0: "", 1: ""})
        for forms in [["Бір файл", "Файлдар"], ["Бір файл"], ["", "%d файл"]]:
            self.assertFalse(translate.apply_translation_to_entry(
                entry, translate.TranslationResult(plural_texts=forms)))
            self.assertEqual(entry.msgstr_plural, {0: "", 1: ""})

    def test_single_slot_requires_plural_count_and_markup(self):
        entry = polib.POEntry(msgid="One file", msgid_plural="<b>%d</b> files", msgstr_plural={0: "old"})
        for text in ("Файл", "%d файл", "<b>Файл</b>"):
            result = translate.TranslationResult(plural_texts=[text])
            self.assertTrue(translate.translation_issue(entry, result))
            self.assertFalse(translate.apply_translation_to_entry(entry, result))
            self.assertEqual(entry.msgstr_plural, {0: "old"})
        valid = translate.TranslationResult(plural_texts=["<b>%d</b> файл"])
        self.assertIsNone(translate.translation_issue(entry, valid))
        self.assertTrue(translate.apply_translation_to_entry(entry, valid))
        self.assertEqual(entry.msgstr_plural, {0: "<b>%d</b> файл"})

    def test_first_slot_cannot_mix_tags_and_placeholders_from_different_sources(self):
        entry = polib.POEntry(msgid="One file", msgid_plural="<b>%d</b> files", msgstr_plural={0: "", 1: ""})
        counted = "<b>%d</b> файл"
        for first, accepted in [("%d файл", False), ("Бір файл", True), (counted, True)]:
            result = translate.TranslationResult(plural_texts=[first, counted])
            self.assertEqual(translate.translation_issue(entry, result) is None, accepted)
            self.assertEqual(translate.apply_translation_to_entry(entry, result), accepted)

    def test_missing_middle_slot_is_not_compacted_or_repeated(self):
        entry = polib.POEntry(msgid="File", msgid_plural="Files", msgstr_plural={0: "", 1: "", 2: ""})
        self.assertEqual(translate.parse_response({"translations": [
            {"id": "0", "text": "fallback", "plural_texts": ["a", None, "c"]}]}), {})
        for forms in (["a", "", "c"], ["a", "b"], ["a", "b", "c", "d"]):
            result = translate.parse_response({"translations": [{"id": "0", "text": "", "plural_texts": forms}]})["0"]
            self.assertFalse(translate.apply_translation_to_entry(entry, result))
            self.assertEqual(entry.msgstr_plural, {0: "", 1: "", 2: ""})

    def test_save_after_rejection_preserves_partial_po_and_valid_counted_forms(self):
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "kk.po")
            po = polib.POFile()
            po.metadata = {"Content-Type": "text/plain; charset=UTF-8"}
            po.append(polib.POEntry(msgid="One file", msgid_plural="%d files", msgstr_plural={0: "Бір файл", 1: ""}))
            po.append(polib.POEntry(msgid="One page", msgid_plural="<b>%d</b> pages", msgstr_plural={0: "", 1: ""}))
            po.append(polib.POEntry(msgid="One day", msgid_plural="%d days", msgstr_plural={0: "", 1: "%d күн"}))
            po.save(path)
            entries, save, output = translate.load_po(path)
            invalid = translate.TranslationResult(plural_texts=["Бір файл", "Файлдар"])
            self.assertFalse(translate.apply_translation_to_entry(entries[0], invalid))
            counted = "<b>%d</b> бет"
            valid = translate.TranslationResult(plural_texts=[counted, counted])
            self.assertTrue(translate.apply_translation_to_entry(entries[1], valid))
            for _ in range(2):
                save()
                saved = polib.pofile(output)
                self.assertEqual(saved[0].msgstr_plural, {0: "Бір файл", 1: ""})
                self.assertEqual(saved[1].msgstr_plural, {0: counted, 1: counted})
                self.assertEqual(saved[2].msgstr_plural, {0: "", 1: "%d күн"})

    def test_android_quantities_use_their_own_source(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "strings.xml"
            path.write_text(
                '<resources><plurals name="files"><item quantity="one">One file</item>'
                '<item quantity="few">%d files</item><item quantity="other">%d files</item>'
                '</plurals></resources>', encoding="utf8")
            entries, _, _ = translate.load_android_xml(str(path))
            result = translate.TranslationResult(plural_texts=["%d файл", "Бір файл", "%d файл"])
            self.assertTrue(translate.apply_translation_to_entry(entries[0], result))
            self.assertEqual(entries[0].msgstr_plural["one"], "Бір файл")

    def test_phrase_senses_and_separate_occurrences(self):
        vocab = translate.build_scoped_vocabulary_entries(
            "sign in|кіру|verb|\nsign in|тіркелу|verb|alternate\nsign|таңба|noun|\n"
            "read-only|тек оқу үшін|adj|\nread|оқу|verb|\nfile|файл|noun|")
        for source, terms in [
            ('<a title="file">Sign in</a> %(file)s {file}', ["sign in", "sign in", "sign"]),
            ("Sign in with a sign", ["sign in", "sign in", "sign"]),
            ("Open in read-only mode", ["read-only", "read"]),
        ]:
            payload = translate.build_translation_message_payload(polib.POEntry(msgid=source), vocab)
            self.assertEqual([v["source_term"] for v in payload["relevant_vocabulary"]], terms)

    def test_only_matching_hints_reach_original_and_retry_requests(self):
        vocab = translate.build_scoped_vocabulary_entries(
            "directory|бума|noun|folder\ncategory|санат|noun|group\n"
            "address|мекенжай|noun|location\nchild|еншілес|noun|tree\n"
            "user category|пайдаланушы санаты|noun|group\nunused|UNRELATED|noun|irrelevant")
        sources = ["Directories", "Directories", "User categories", "Addresses", "Children", "Hello"]
        messages = {
            str(i): translate.build_prompt_message_payload(polib.POEntry(msgid=source))
            for i, source in enumerate(sources)
        }
        for retry in (False, True):
            contents = translate.build_translation_request_contents(
                messages, "en", "kk", translation_rules="Keep it short.",
                vocabulary=vocab, force_non_empty=retry)
            payload = contents[0].parts[1].function_response.response
            self.assertNotIn("vocabulary", payload)
            self.assertNotIn("UNRELATED", str(payload))
            self.assertEqual(payload["translation_rules"], "Keep it short.")
            self.assertEqual(
                [hint["source_term"] for hint in payload["relevant_vocabulary"]],
                ["address", "category", "child", "directory", "user category"],
            )
            self.assertTrue(all("message_ids" not in hint for hint in payload["relevant_vocabulary"]))
            for msg in payload["messages"].values():
                self.assertNotIn("relevant_vocabulary", msg)

    def test_batch_cap(self):
        for count in (1, 76, 99, 149, 299, 300, 301):
            batches = translate.build_batches(list(range(count)), 4, 75)
            self.assertLessEqual(max(map(len, batches)), 75)
            self.assertEqual(sum(batches, []), list(range(count)))

    def test_retry_only_invalid_and_report_remaining_rejection(self):
        entries = [polib.POEntry(msgid=s) for s in ("Save", "Open %s", "&Close")]
        job = translate.TranslationFileJob(
            file_path="input.po", file_kind=translate.FileKind.PO, entries=entries,
            save_callback=Mock(), output_path="output.po")
        batch = [translate.TranslationQueueItem(job=job, entry=e) for e in entries]
        provider = Mock()
        provider.generate_with_retry = AsyncMock(side_effect=[
            {"translations": [{"id": "0", "text": "Сақтау"}, {"id": "1", "text": "Ашу"},
                              {"id": "2", "text": "Жабу"}]},
            {"translations": [{"id": "1", "text": "%s ашу"}, {"id": "2", "text": "Жабу"}]},
        ])
        reports = {}
        with patch.object(
            translate,
            "build_translation_request_contents",
            wraps=translate.build_translation_request_contents,
        ) as build:
            asyncio.run(translate.run_translation_batches(
                provider=provider, client=None, model="test", translation_config=None,
                all_batches=[batch], total=3, parallel_requests=1, source_lang="en",
                target_lang="kk", project_rules=None,
                scoped_vocabulary_entries=translate.build_scoped_vocabulary_entries("open|ашу|verb|action"),
                warning_items_by_output_path=reports))
        retry_payload = provider.build_request_contents.call_args.kwargs["payload"]
        self.assertEqual(retry_payload["relevant_vocabulary"][0]["target_term"], "ашу")
        self.assertEqual(set(build.call_args.args[0]), {"1", "2"})
        self.assertEqual([e.msgstr for e in entries], ["Сақтау", "%s ашу", ""])
        report, = reports["output.po"]
        self.assertFalse(report["applied"])
        self.assertEqual(report["warnings"][0]["code"], "translate.format_mismatch")

    def test_retry_plural_only_response_for_singular_entry(self):
        for retry_text in ("", "Сақтау"):
            with self.subTest(retry_text=retry_text):
                entries = [polib.POEntry(msgid="Save"), polib.POEntry(msgid="File", msgid_plural="Files",
                                                                       msgstr_plural={0: "", 1: ""})]
                job = translate.TranslationFileJob(
                    file_path="input.po", file_kind=translate.FileKind.PO, entries=entries,
                    save_callback=Mock(), output_path="output.po")
                batch = [translate.TranslationQueueItem(job=job, entry=e) for e in entries]
                provider = Mock()
                provider.generate_with_retry = AsyncMock(side_effect=[
                    {"translations": [{"id": "0", "text": "", "plural_texts": ["Wrong"]},
                                      {"id": "1", "text": "", "plural_texts": ["One", "Many"]}]},
                    {"translations": [{"id": "0", "text": retry_text, "plural_texts": ["Wrong"]}]},
                ])
                reports = {}
                with patch.object(translate, "build_translation_request_contents") as build:
                    count, _ = asyncio.run(translate.run_translation_batches(
                        provider=provider, client=None, model="test", translation_config=None,
                        all_batches=[batch], total=2, parallel_requests=1, source_lang="en",
                        target_lang="kk", project_rules=None, scoped_vocabulary_entries=[],
                        warning_items_by_output_path=reports))
                if retry_text:
                    self.assertEqual(reports, {})
                else:
                    self.assertFalse(reports["output.po"][0]["applied"])
                self.assertEqual(provider.generate_with_retry.await_count, 2)
                self.assertEqual(list(build.call_args.args[0]), ["0"])
                self.assertEqual(count, 2 if retry_text else 1)
                self.assertEqual(entries[0].msgstr, retry_text)
                self.assertEqual(entries[1].msgstr_plural, {0: "One", 1: "Many"})

    def test_vocabulary_handles_inline_mnemonics_and_separating_tags(self):
        entries = translate.build_scoped_vocabulary_entries(
            "save as|басқаша сақтау|verb|\nsave|сақтау|verb|\nfile|файл|noun|\n"
            "filename|файл атауы|noun|\nframe|кадр|noun|\nopen|ашу|verb|")
        for source, expected in [
            ("Sa_ve Fi_le", {"save", "file"}), ("Fra_me Op_en", {"frame", "open"}),
            ("Save<br>File", {"save", "file"}), ("<b>Save</b><br/>File", {"save", "file"}),
            ("Sa<b>v</b>e", {"save"}),
            ("Save<br>As", {"save"}), ("Save\nAs", {"save"}), (r"Save\nAs", {"save"}),
            ("File_name", set()),
            ("https://example.com/file --save %(open)s {frame}", set()),
        ]:
            with self.subTest(source=source):
                payload = translate.build_translation_message_payload(polib.POEntry(msgid=source), entries)
                self.assertEqual({v["source_term"] for v in payload.get("relevant_vocabulary", [])}, expected)

    def test_validate_translation_files_rejects_output_overwriting_input(self):
        with TemporaryDirectory() as directory:
            first = Path(directory) / "ui.po"
            second = Path(directory) / "ui.ai-translated.po"
            first.write_text('msgid "Save"\nmsgstr ""\n', encoding="utf8")
            second.write_text('msgid "Save"\nmsgstr "Сақтау"\n', encoding="utf8")
            for pair in ([str(first), str(second)], [str(second), str(first)]):
                with self.subTest(pair=pair):
                    with self.assertRaisesRegex(ValueError, "would overwrite input file"):
                        translate.validate_translation_files(pair)

    def test_empty_result_does_not_emit_structural_rejection_warning(self):
        entries = [polib.POEntry(msgid="Open %s")]
        job = translate.TranslationFileJob(
            file_path="input.po", file_kind=translate.FileKind.PO, entries=entries,
            save_callback=Mock(), output_path="output.po")
        batch = [translate.TranslationQueueItem(job=job, entry=entries[0])]
        provider = Mock()
        provider.generate_with_retry = AsyncMock(side_effect=[
            {"translations": [{"id": "0", "text": ""}]},
            {"translations": [{"id": "0", "text": ""}]},
        ])
        reports = {}
        asyncio.run(translate.run_translation_batches(
            provider=provider, client=None, model="test", translation_config=None,
            all_batches=[batch], total=1, parallel_requests=1, source_lang="en",
            target_lang="kk", project_rules=None,
            scoped_vocabulary_entries=[], warning_items_by_output_path=reports))
        self.assertEqual(entries[0].msgstr, "")
        self.assertEqual(reports, {})

    def test_kazakh_translation_prompt_combines_style_and_shared_rules_once(self):
        rules = Path("data/locales/kk/rules.md").read_text(encoding="utf-8")
        provider = Mock()
        translate.build_translation_generation_config(provider=provider, project_rules=rules)
        prompt = provider.build_generation_config.call_args.kwargs["system_instruction"]
        self.assertEqual(prompt.count(rules.strip()), 1)
        for phrase in ("meaning and part of speech", "standalone UI labels",
                       "Drag&Drop", "silently proofread", "Ашу батырмасын шертіңіз"):
            self.assertIn(phrase, prompt)

    def test_translate_system_instruction_and_payload_cleanup(self):
        from core import translation_checks
        from tasks import check_translations as check, revise_translations as revise

        self.assertIn("PRIORITY ORDER:", translate.SYSTEM_INSTRUCTION)
        self.assertIn("explicit banned-word rules (when supplied)", translate.SYSTEM_INSTRUCTION)
        self.assertNotIn("Kazakh", translate.SYSTEM_INSTRUCTION)
        for sys_prompt in (
            translate.SYSTEM_INSTRUCTION,
            check.CHECK_SYSTEM_INSTRUCTION,
            revise.REVISION_SYSTEM_INSTRUCTION,
        ):
            self.assertIn("Inflect approved terms naturally", sys_prompt)
        kk_instruction = translate.build_translation_system_instruction("kk")
        self.assertIn("real writing system", kk_instruction)
        self.assertNotIn("TARGET SCRIPT:", kk_instruction)
        self.assertNotIn("Kazakh", kk_instruction)
        payload = translate.build_translation_request_payload({"0": {"source": "Save"}}, "en", "kk")
        self.assertNotIn("force_non_empty", payload)
        # Word choices are prompt-driven rules, not regex-rejected in form_issue.
        self.assertIsNone(translation_checks.form_issue("Open folder", "Қалтаны ашу"))
        self.assertFalse(hasattr(translation_checks, "find_banned_words"))

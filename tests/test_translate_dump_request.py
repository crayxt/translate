import json
import os
import tempfile
import unittest
from unittest.mock import patch

import httpx

import process_gui
from core.http_debug import DUMMY_API_KEY, sanitize_headers, sanitize_url
from tasks import translate as translate_task


class HttpDebugSanitizationTests(unittest.TestCase):
    def test_sanitize_headers_strips_auth_and_secret_values(self):
        headers = httpx.Headers(
            {
                "content-type": "application/json",
                "Authorization": f"Bearer {DUMMY_API_KEY}",
                "x-api-key": DUMMY_API_KEY,
                "x-goog-api-key": DUMMY_API_KEY,
                "x-custom-secret": f"prefix-{DUMMY_API_KEY}-suffix",
                "user-agent": "test-client/1.0",
            }
        )
        cleaned = sanitize_headers(headers)
        self.assertEqual(
            cleaned,
            {
                "content-type": "application/json",
                "user-agent": "test-client/1.0",
            },
        )

    def test_sanitize_url_strips_key_query_params(self):
        url = f"https://example.test/v1/gen?alt=json&key={DUMMY_API_KEY}&foo=bar"
        self.assertEqual(sanitize_url(url), "https://example.test/v1/gen?alt=json&foo=bar")


class TranslateDumpRequestTests(unittest.TestCase):
    def _write_sample_po(self, directory: str) -> str:
        po_path = os.path.join(directory, "sample.po")
        with open(po_path, "w", encoding="utf-8") as handle:
            handle.write(
                'msgid ""\n'
                'msgstr ""\n'
                '"Language: kk\\n"\n'
                '"Content-Type: text/plain; charset=UTF-8\\n"\n\n'
                'msgid "Save"\n'
                'msgstr ""\n'
            )
        return po_path

    def _run_dump(self, *, provider: str, model: str, env_overrides: dict[str, str] | None = None, flex_mode: bool = False):
        with tempfile.TemporaryDirectory() as tmpdir:
            po_path = self._write_sample_po(tmpdir)
            dump_path = os.path.join(tmpdir, "out", f"{provider}.json")
            env = {
                "GOOGLE_API_KEY": "",
                "OPENAI_API_KEY": "",
                "DEEPSEEK_API_KEY": "",
                "ANTHROPIC_API_KEY": "",
                "GOOGLE_GENAI_USE_VERTEXAI": "0",
            }
            if env_overrides:
                env.update(env_overrides)
            config = translate_task.TranslationRunConfig(
                files=[po_path],
                source_file=None,
                source_lang="en",
                target_lang="kk",
                provider=provider,
                model=model,
                thinking_level=None,
                batch_size=10,
                parallel_requests=1,
                glossary=None,
                rules=None,
                rules_str="Keep UI concise.",
                translation_scope=translate_task.DEFAULT_TRANSLATION_SCOPE,
                flex_mode=flex_mode,
                warnings_report=False,
                dump_request=dump_path,
            )
            with patch.dict(os.environ, env, clear=False):
                translate_task.run_translation(config)

            self.assertTrue(os.path.isfile(dump_path))
            self.assertFalse(os.path.exists(os.path.join(tmpdir, "sample.ai-translated.po")))
            with open(dump_path, "r", encoding="utf-8") as handle:
                raw_text = handle.read()
            self.assertNotIn(DUMMY_API_KEY, raw_text)
            return json.loads(raw_text)

    def test_dump_request_gemini_studio(self):
        data = self._run_dump(provider="gemini", model="gemini-3-flash-preview")
        self.assertEqual(data["provider"], "gemini")
        self.assertEqual(data["total_batches"], 1)
        req = data["requests"][0]
        self.assertEqual(req["method"], "POST")
        self.assertIn("generativelanguage.googleapis.com", req["url"])
        self.assertIn("gemini-3-flash-preview:generateContent", req["url"])
        self.assertNotIn("x-goog-api-key", {k.lower() for k in req["headers"]})
        self.assertIn("contents", req["body"])
        self.assertIn("systemInstruction", req["body"])
        self.assertIn("PROJECT TRANSLATION RULES:", req["body"]["systemInstruction"]["parts"][0]["text"])
        self.assertIn("Keep UI concise.", req["body"]["systemInstruction"]["parts"][0]["text"])
        self.assertNotIn("translation_rules", json.dumps(req["body"]["contents"]))
        self.assertIn("generationConfig", req["body"])

    def test_dump_request_gemini_vertex_flex(self):
        data = self._run_dump(
            provider="gemini",
            model="gemini-3-flash-preview",
            env_overrides={"GOOGLE_GENAI_USE_VERTEXAI": "1"},
            flex_mode=True,
        )
        req = data["requests"][0]
        self.assertIn("aiplatform.googleapis.com/v1/", req["url"])
        self.assertNotIn("x-goog-api-key", {k.lower() for k in req["headers"]})
        self.assertIn("contents", req["body"])

    def test_dump_request_openai(self):
        data = self._run_dump(provider="openai", model="gpt-5-mini")
        req = data["requests"][0]
        self.assertEqual(req["method"], "POST")
        self.assertEqual(req["url"], "https://api.openai.com/v1/responses")
        self.assertNotIn("authorization", {k.lower() for k in req["headers"]})
        self.assertEqual(req["body"]["model"], "gpt-5-mini")
        self.assertIn("input", req["body"])
        self.assertIn("instructions", req["body"])
        self.assertIn("PROJECT TRANSLATION RULES:", req["body"]["instructions"])
        self.assertIn("Keep UI concise.", req["body"]["instructions"])
        self.assertNotIn("translation_rules", req["body"]["input"])
        self.assertIn("text", req["body"])

    def test_dump_request_deepseek(self):
        data = self._run_dump(provider="deepseek", model="deepseek-v4-flash")
        req = data["requests"][0]
        self.assertEqual(req["method"], "POST")
        self.assertEqual(req["url"], "https://api.deepseek.com/chat/completions")
        self.assertNotIn("authorization", {k.lower() for k in req["headers"]})
        self.assertEqual(req["body"]["model"], "deepseek-v4-flash")
        self.assertIn("messages", req["body"])
        self.assertIn("PROJECT TRANSLATION RULES:", req["body"]["messages"][0]["content"])
        self.assertIn("Keep UI concise.", req["body"]["messages"][0]["content"])
        self.assertNotIn("translation_rules", req["body"]["messages"][1]["content"])
        self.assertEqual(req["body"]["response_format"], {"type": "json_object"})

    def test_dump_request_anthropic(self):
        data = self._run_dump(provider="anthropic", model="claude-sonnet-4-20250514")
        req = data["requests"][0]
        self.assertEqual(req["method"], "POST")
        self.assertEqual(req["url"], "https://api.anthropic.com/v1/messages")
        self.assertNotIn("x-api-key", {k.lower() for k in req["headers"]})
        self.assertEqual(req["body"]["model"], "claude-sonnet-4-20250514")
        self.assertIn("messages", req["body"])
        self.assertIn("system", req["body"])
        self.assertIn("PROJECT TRANSLATION RULES:", req["body"]["system"])
        self.assertIn("Keep UI concise.", req["body"]["system"])
        self.assertNotIn("translation_rules", json.dumps(req["body"]["messages"]))
        self.assertIn("tools", req["body"])

    def test_generation_configs_include_project_rules_for_translate_check_revise(self):
        from tasks import check_translations as check_task
        from tasks import revise_translations as revise_task
        from core.providers import get_translation_provider

        openai_provider = get_translation_provider("openai")
        for cfg in (
            translate_task.build_translation_generation_config(
                provider=openai_provider,
                project_rules="Keep labels concise.",
            ),
            check_task.build_check_generation_config(
                provider=openai_provider,
                project_rules="Keep labels concise.",
            ),
            revise_task.build_revision_generation_config(
                provider=openai_provider,
                project_rules="Keep labels concise.",
            ),
        ):
            self.assertIn("PROJECT TRANSLATION RULES:\nKeep labels concise.", cfg["instructions"])


class GuiDebugRequestTests(unittest.TestCase):
    def test_build_process_command_with_dump_request_does_not_require_api_key(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            po_path = os.path.join(tmpdir, "ui.po")
            with open(po_path, "w", encoding="utf-8") as handle:
                handle.write('msgid "Open"\nmsgstr ""\n')
            dump_path = os.path.join(tmpdir, "req.json")
            config = process_gui.ProcessGuiConfig(
                input_file=po_path,
                target_lang="kk",
                provider="openai",
                model="gpt-5-mini",
                warnings_report=True,
                api_key="",
            )
            with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
                errors = process_gui.validate_process_gui_config(config, environ={}, require_api_key=False)
                self.assertEqual(errors, [])
                command = process_gui.build_process_command(config, dump_request_path=dump_path)
            self.assertIn("--dump-request", command)
            self.assertEqual(command[command.index("--dump-request") + 1], dump_path)
            self.assertNotIn("--warnings-report", command)

    def test_build_default_debug_request_filename(self):
        config = process_gui.ProcessGuiConfig(
            input_file=r"C:\tmp\app_messages.po",
            provider="gemini",
        )
        self.assertEqual(
            process_gui.build_default_debug_request_filename(config),
            "app_messages.gemini.debug-request.json",
        )


if __name__ == "__main__":
    unittest.main()

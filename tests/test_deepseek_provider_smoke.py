import asyncio
import os
import unittest
from unittest.mock import patch

from core.providers.deepseek import DeepSeekRequestContents, DeepSeekTranslationProvider
from tasks import check_translations, translate


class _DummyResponses:
    def __init__(self, output_text: str):
        self.output_text = output_text
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return type("Response", (), {"output_text": self.output_text})()


class _DummyClient:
    def __init__(self, output_text: str):
        self.responses = _DummyResponses(output_text)


class DeepSeekProviderSmokeTests(unittest.TestCase):
    def test_create_client_from_env_uses_timeout_and_default_base_url(self):
        provider = DeepSeekTranslationProvider()

        with patch.dict(
            os.environ,
            {
                provider.api_key_env: "test-key",
                provider.timeout_env: "123",
            },
            clear=True,
        ):
            with patch("core.providers.deepseek.OpenAI", return_value="client") as openai_cls:
                client = provider.create_client_from_env()

        self.assertEqual(client, "client")
        self.assertEqual(openai_cls.call_args.kwargs["api_key"], "test-key")
        self.assertEqual(openai_cls.call_args.kwargs["base_url"], "https://api.deepseek.com")
        self.assertEqual(openai_cls.call_args.kwargs["timeout"], 123.0)
        self.assertEqual(openai_cls.call_args.kwargs["max_retries"], 0)

    def test_create_client_from_env_supports_base_url_override(self):
        provider = DeepSeekTranslationProvider()

        with patch.dict(
            os.environ,
            {
                provider.api_key_env: "test-key",
                provider.base_url_env: "https://proxy.example.invalid/deepseek",
            },
            clear=True,
        ):
            with patch("core.providers.deepseek.OpenAI", return_value="client") as openai_cls:
                provider.create_client_from_env()

        self.assertEqual(
            openai_cls.call_args.kwargs["base_url"],
            "https://proxy.example.invalid/deepseek",
        )

    def test_build_generation_config_includes_schema_instruction_and_reasoning(self):
        provider = DeepSeekTranslationProvider()

        config = provider.build_generation_config(
            thinking_level="low",
            json_schema=translate.TRANSLATION_RESPONSE_SCHEMA,
            system_instruction="You are a translator.",
            flex_mode=True,
        )

        self.assertEqual(config["instructions"], "You are a translator.")
        self.assertEqual(config["reasoning"], {"effort": "low"})
        self.assertNotIn("service_tier", config)
        self.assertEqual(config["text"]["format"]["type"], "json_schema")
        self.assertTrue(config["text"]["format"]["strict"])
        item_schema = config["text"]["format"]["schema"]["properties"]["translations"]["items"]
        self.assertEqual(item_schema["required"], ["id", "text", "plural_texts", "warnings"])
        self.assertEqual(item_schema["properties"]["plural_texts"]["type"], ["array", "null"])

        check_config = provider.build_generation_config(
            thinking_level=None,
            json_schema=check_translations.CHECK_RESPONSE_SCHEMA,
            system_instruction="You are a reviewer.",
        )
        self.assertNotIn("reasoning", check_config)
        self.assertEqual(check_config["text"]["format"]["type"], "json_schema")

    def test_generate_with_retry_merges_task_instruction_and_uses_responses_api(self):
        provider = DeepSeekTranslationProvider()
        client = _DummyClient('{"translations":[{"id":"0","text":"Ashu"}]}')

        response = asyncio.run(
            provider.generate_with_retry(
                client=client,
                model="deepseek-flash",
                contents=DeepSeekRequestContents(
                    task_instruction="Read the batch payload from the user input JSON.",
                    payload_text='Batch payload (JSON):\n{"messages":{"0":{"source":"Open"}}}',
                ),
                batch_label="batch 1/1",
                max_attempts=1,
                config={
                    "instructions": "Translate",
                    "reasoning": {"effort": "low"},
                },
            )
        )

        self.assertEqual(response.text, '{"translations":[{"id":"0","text":"Ashu"}]}')
        self.assertEqual(response.parsed["translations"][0]["text"], "Ashu")
        self.assertEqual(client.responses.calls[0]["model"], "deepseek-flash")
        self.assertEqual(
            client.responses.calls[0]["instructions"],
            "Translate\n\nRead the batch payload from the user input JSON.",
        )
        self.assertEqual(
            client.responses.calls[0]["input"],
            'Batch payload (JSON):\n{"messages":{"0":{"source":"Open"}}}',
        )
        self.assertEqual(client.responses.calls[0]["reasoning"], {"effort": "low"})


if __name__ == "__main__":
    unittest.main()

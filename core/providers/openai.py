from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from typing import Any, Dict

import httpx
from openai import OpenAI

from core.entries import json_load_maybe
from core.http_debug import DUMMY_API_KEY, HttpCaptureTransport, capture_httpx_request
from core.providers.openai_base import OpenAIBaseProvider, OpenAICompatibleResponse


@dataclass(frozen=True)
class OpenAIRequestContents:
    """Separates the per-task instruction from the per-batch payload."""
    task_instruction: str
    payload_text: str


class OpenAITranslationProvider(OpenAIBaseProvider):
    name = "openai"
    default_model = "gpt-5-mini"
    api_key_env = "OPENAI_API_KEY"
    base_url_env = "OPENAI_BASE_URL"
    timeout_env = "OPENAI_TIMEOUT_SECONDS"
    supports_structured_json = True
    supports_structured_input = False
    supports_thinking = True
    supports_flex_mode = True
    supports_seed = False

    def create_client_from_env(self, *, flex_mode: bool = False) -> OpenAI:
        _ = flex_mode
        api_key = self._read_api_key()
        base_url = str(os.getenv(self.base_url_env, "")).strip() or None
        timeout = self._read_timeout_seconds()
        return OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=0,
        )

    def build_request_contents(
        self,
        *,
        task_instruction: str,
        function_name: str,
        payload: dict[str, Any],
        fallback_prompt: str,
    ) -> OpenAIRequestContents:
        _ = fallback_prompt
        _ = function_name
        payload_json = json.dumps(payload, ensure_ascii=False, indent=2)
        return OpenAIRequestContents(
            task_instruction=task_instruction,
            payload_text=f"Batch payload (JSON):\n{payload_json}",
        )

    def build_generation_config(
        self,
        *,
        thinking_level: str | None,
        json_schema: dict[str, Any] | None,
        system_instruction: str | None,
        flex_mode: bool = False,
        seed: int | None = None,
    ) -> dict[str, Any]:
        _ = seed
        config: Dict[str, Any] = {}
        if json_schema is not None:
            normalized_schema = self._normalize_response_schema(json_schema)
            config["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "response_payload",
                    "schema": normalized_schema,
                    "strict": True,
                }
            }
        if system_instruction and system_instruction.strip():
            config["instructions"] = system_instruction.strip()
        if flex_mode:
            config["service_tier"] = "flex"
        if thinking_level is not None:
            normalized = str(thinking_level).strip().lower()
            if normalized:
                config["reasoning"] = {"effort": normalized}
        return config

    def _build_request_kwargs(
        self,
        *,
        model: str,
        contents: Any,
        config: dict[str, Any] | None,
    ) -> Dict[str, Any]:
        effective_config = dict(config) if config else {}
        if isinstance(contents, OpenAIRequestContents):
            input_text = contents.payload_text
            if "instructions" in effective_config and contents.task_instruction:
                effective_config["instructions"] = (
                    f"{effective_config['instructions']}\n\n{contents.task_instruction}"
                )
            elif contents.task_instruction:
                effective_config["instructions"] = contents.task_instruction
        else:
            input_text = contents
        request_kwargs: Dict[str, Any] = {"model": model, "input": input_text}
        if effective_config:
            request_kwargs.update(effective_config)
        return request_kwargs

    async def generate_with_retry(
        self,
        *,
        client: OpenAI,
        model: str,
        contents: Any,
        batch_label: str,
        max_attempts: int,
        config: dict[str, Any] | None,
    ) -> OpenAICompatibleResponse:
        request_kwargs = self._build_request_kwargs(
            model=model,
            contents=contents,
            config=config,
        )

        def parse_output(response: Any) -> OpenAICompatibleResponse:
            text = getattr(response, "output_text", "") or ""
            return OpenAICompatibleResponse(
                parsed=json_load_maybe(text),
                text=text,
            )

        return await self._perform_retry_loop(
            async_api_call=lambda: asyncio.to_thread(client.responses.create, **request_kwargs),
            batch_label=batch_label,
            max_attempts=max_attempts,
            parse_output_fn=parse_output,
        )

    def capture_http_request(
        self,
        *,
        model: str,
        contents: Any,
        config: dict[str, Any] | None,
        flex_mode: bool = False,
    ) -> dict[str, Any]:
        _ = flex_mode
        request_kwargs = self._build_request_kwargs(
            model=model,
            contents=contents,
            config=config,
        )
        base_url = str(os.getenv(self.base_url_env, "")).strip() or None
        timeout = self._read_timeout_seconds()
        transport = HttpCaptureTransport()
        with httpx.Client(transport=transport) as http_client:
            client = OpenAI(
                api_key=DUMMY_API_KEY,
                base_url=base_url,
                timeout=timeout,
                max_retries=0,
                http_client=http_client,
            )
            return capture_httpx_request(
                lambda: client.responses.create(**request_kwargs),
                transport,
            )

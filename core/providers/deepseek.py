from __future__ import annotations

from typing import Any

import httpx
from openai import OpenAI

from core.http_debug import DUMMY_API_KEY, HttpCaptureTransport, capture_httpx_request
from core.providers.openai_base import (
    OpenAIBaseProvider,
    OpenAICompatibleResponse,
    ResponsesRequestContents,
)

DeepSeekRequestContents = ResponsesRequestContents


class DeepSeekTranslationProvider(OpenAIBaseProvider):
    name = "deepseek"
    default_model = "deepseek-flash"
    api_key_env = "DEEPSEEK_API_KEY"
    base_url_env = "DEEPSEEK_BASE_URL"
    default_base_url = "https://api.deepseek.com"
    timeout_env = "DEEPSEEK_TIMEOUT_SECONDS"
    supports_structured_json = True
    supports_structured_input = False
    supports_thinking = True
    supports_flex_mode = False
    supports_seed = False

    def create_client_from_env(self, *, flex_mode: bool = False) -> OpenAI:
        _ = flex_mode
        api_key = self._read_api_key()
        base_url = self._resolve_base_url()
        timeout = self._read_timeout_seconds()
        return OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=0,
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
        base_url = self._resolve_base_url()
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


__all__ = [
    "DeepSeekRequestContents",
    "DeepSeekTranslationProvider",
    "OpenAICompatibleResponse",
]

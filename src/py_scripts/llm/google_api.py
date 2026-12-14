"""Klient for Google Gemini API (v1beta REST, utan krav om eksterne pakkar)."""

from __future__ import annotations

import urllib.parse
from typing import Any

from py_scripts.llm.base import ChatMessage, ChatResponse, LLMClient, LLMError, http_json_request

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


class GoogleGeminiClient(LLMClient):
    """Klient mot Google Gemini API via x-goog-api-key."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.5-flash",
        timeout: float = 120.0,
        api_base: str = GEMINI_API_BASE,
    ) -> None:
        if not api_key:
            raise LLMError("Manglar GOOGLE_API_KEY (eller GEMINI_API_KEY) for Google API.")
        self.provider_name = "google"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.api_base = api_base.rstrip("/")

    def _headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.api_key}

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                role = "model" if msg.role == "assistant" else "user"
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for img in msg.images:
                    parts.append(
                        {
                            "inlineData": {
                                "mimeType": img.mime_type,
                                "data": img.data_base64,
                            }
                        }
                    )
                contents.append({"role": role, "parts": parts})

        if not contents:
            raise LLMError("Meldingslista må innehalde minst éi brukarmelding.")

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_parts)}]
            }

        gen_config: dict[str, Any] = {}
        if temperature is not None:
            gen_config["temperature"] = temperature
        if max_tokens is not None:
            gen_config["maxOutputTokens"] = max_tokens
        if json_mode:
            gen_config["responseMimeType"] = "application/json"
        if gen_config:
            payload["generationConfig"] = gen_config

        model_id = self.model.removeprefix("models/")
        encoded_model = urllib.parse.quote(model_id, safe="")
        url = f"{self.api_base}/models/{encoded_model}:generateContent"

        data = http_json_request(
            url,
            method="POST",
            headers=self._headers(),
            payload=payload,
            timeout=self.timeout,
        )

        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError("Tomt svar frå Google Gemini API (ingen candidates i responsen).")

        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(str(part.get("text", "")) for part in parts if isinstance(part, dict))

        return ChatResponse(
            text=text,
            provider=self.provider_name,
            model=model_id,
            usage=dict(data.get("usageMetadata") or {}),
            raw=data,
        )

    def list_models(self) -> list[str]:
        data = http_json_request(
            f"{self.api_base}/models",
            method="GET",
            headers=self._headers(),
            timeout=min(self.timeout, 30.0),
        )
        models: list[str] = []
        for item in data.get("models") or []:
            if not isinstance(item, dict):
                continue
            methods = item.get("supportedGenerationMethods") or []
            if methods and "generateContent" not in methods:
                continue
            name = str(item.get("name", "")).removeprefix("models/")
            if name:
                models.append(name)
        return sorted(models)

"""OpenAI-kompatibel klient – brukt av KIX UiB og Ollama."""

from __future__ import annotations

from typing import Any

from py_scripts.llm.base import ChatMessage, ChatResponse, LLMClient, LLMError, http_json_request


def normalize_openai_base_url(base_url: str) -> str:
    """Normaliser base-URL slik at han peikar på /v1 utan doble skråstrekar."""
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        raise LLMError("base_url kan ikkje vere tom.")
    if cleaned.endswith("/chat/completions"):
        cleaned = cleaned[: -len("/chat/completions")].rstrip("/")
    if cleaned.endswith("/v1") or "/v1/" in cleaned:
        return cleaned
    return f"{cleaned}/v1"


class OpenAICompatClient(LLMClient):
    """Klient mot OpenAI-kompatible endepunkt (/v1/chat/completions og /v1/models)."""

    def __init__(
        self,
        *,
        provider_name: str,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 120.0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.api_base = normalize_openai_base_url(base_url)
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.extra_headers = dict(extra_headers or {})

    def _headers(self) -> dict[str, str]:
        headers = dict(self.extra_headers)
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _serialize_message(self, msg: ChatMessage) -> dict[str, Any]:
        if not msg.images:
            return {"role": msg.role, "content": msg.content}
        parts: list[dict[str, Any]] = []
        if msg.content:
            parts.append({"type": "text", "text": msg.content})
        for img in msg.images:
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": img.data_url},
                }
            )
        return {"role": msg.role, "content": parts}

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [self._serialize_message(m) for m in messages],
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        data = http_json_request(
            f"{self.api_base}/chat/completions",
            method="POST",
            headers=self._headers(),
            payload=payload,
            timeout=self.timeout,
        )

        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"Tomt svar frå {self.provider_name} (ingen choices i responsen).")

        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            text = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        else:
            text = str(content or "")

        return ChatResponse(
            text=text,
            provider=self.provider_name,
            model=str(data.get("model") or self.model),
            usage=dict(data.get("usage") or {}),
            raw=data,
        )

    def list_models(self) -> list[str]:
        data = http_json_request(
            f"{self.api_base}/models",
            method="GET",
            headers=self._headers(),
            timeout=min(self.timeout, 30.0),
        )
        items = data.get("data") or []
        models = [str(item["id"]) for item in items if isinstance(item, dict) and "id" in item]
        return sorted(models)

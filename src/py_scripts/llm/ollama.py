"""Klient for lokale modellar via Ollama (/api/chat + /api/tags)."""

from __future__ import annotations

from typing import Any

from py_scripts.llm.base import ChatMessage, ChatResponse, LLMClient, LLMError, http_json_request


class OllamaClient(LLMClient):
    """Brukar Ollama sitt native /api/chat-grensesnitt (støttar bilete, JSON-format og think=False)."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "gemma4:12b",
        timeout: float = 240.0,
    ) -> None:
        self.provider_name = "ollama"
        self.ollama_root = base_url.strip().rstrip("/")
        if self.ollama_root.endswith("/v1"):
            self.ollama_root = self.ollama_root[: -len("/v1")]
        self.model = model
        self.timeout = timeout

    def _serialize_message(self, msg: ChatMessage) -> dict[str, Any]:
        entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
        if msg.images:
            entry["images"] = [img.data_base64 for img in msg.images]
        return entry

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        options: dict[str, Any] = {}
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [self._serialize_message(m) for m in messages],
            "stream": False,
        }
        if options:
            payload["options"] = options
        if json_mode:
            payload["format"] = "json"
            payload["think"] = False

        data = http_json_request(
            f"{self.ollama_root}/api/chat",
            method="POST",
            payload=payload,
            timeout=self.timeout,
        )

        message = data.get("message") or {}
        text = str(message.get("content") or "")
        if not text and message.get("thinking"):
            text = str(message.get("thinking"))

        usage: dict[str, Any] = {}
        if "prompt_eval_count" in data:
            usage["prompt_tokens"] = data["prompt_eval_count"]
        if "eval_count" in data:
            usage["completion_tokens"] = data["eval_count"]

        return ChatResponse(
            text=text,
            provider=self.provider_name,
            model=str(data.get("model") or self.model),
            usage=usage,
            raw=data,
        )

    def list_models(self) -> list[str]:
        try:
            data = http_json_request(
                f"{self.ollama_root}/api/tags",
                method="GET",
                timeout=min(self.timeout, 10.0),
            )
        except LLMError as exc:
            raise LLMError(
                f"Får ikkje kontakt med lokal Ollama på {self.ollama_root}. "
                f"Start Ollama med `ollama serve` (eller `sudo systemctl start ollama`). "
                f"Detaljar: {exc}"
            ) from exc

        models = [
            str(item["name"])
            for item in (data.get("models") or [])
            if isinstance(item, dict) and "name" in item
        ]
        return sorted(models)

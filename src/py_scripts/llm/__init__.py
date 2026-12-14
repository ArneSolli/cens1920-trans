"""Fabrikkfunksjon for å opprette klient mot KIX UiB, Google API, Ollama eller Antigravity."""

from __future__ import annotations

from py_scripts.config import Settings, VALID_PROVIDERS, load_settings
from py_scripts.llm.antigravity import AntigravityClient
from py_scripts.llm.base import ChatMessage, ChatResponse, ImageAttachment, LLMClient, LLMError
from py_scripts.llm.google_api import GoogleGeminiClient
from py_scripts.llm.ollama import OllamaClient
from py_scripts.llm.openai_compat import OpenAICompatClient


def create_client(
    provider: str | None = None,
    *,
    model: str | None = None,
    settings: Settings | None = None,
) -> LLMClient:
    """Opprett ein standardisert LLM-klient for vald leverandør."""
    cfg = settings or load_settings()
    chosen = (provider or cfg.default_provider).strip().lower()

    if chosen == "kix":
        if not cfg.kix_base_url or not cfg.kix_api_key:
            raise LLMError(
                "KIX UiB er ikkje ferdig konfigurert. "
                "Sett KIX_BASE_URL og KIX_API_KEY i .env."
            )
        return OpenAICompatClient(
            provider_name="kix",
            base_url=cfg.kix_base_url,
            api_key=cfg.kix_api_key,
            model=model or cfg.kix_model,
            timeout=cfg.timeout_seconds,
        )

    if chosen == "ntnu":
        if not cfg.ntnu_base_url or not cfg.ntnu_api_key:
            raise LLMError(
                "KIX NTNU er ikkje ferdig konfigurert. "
                "Sett NTNU_API_KEY (og KIX_BASE_URL / NTNU_BASE_URL) i .env."
            )
        return OpenAICompatClient(
            provider_name="ntnu",
            base_url=cfg.ntnu_base_url,
            api_key=cfg.ntnu_api_key,
            model=model or cfg.ntnu_model,
            timeout=cfg.timeout_seconds,
        )

    if chosen == "google":
        return GoogleGeminiClient(
            api_key=cfg.google_api_key,
            model=model or cfg.google_model,
            timeout=cfg.timeout_seconds,
        )

    if chosen == "ollama":
        return OllamaClient(
            base_url=cfg.ollama_base_url,
            model=model or cfg.ollama_model,
            timeout=cfg.timeout_seconds,
        )

    if chosen == "antigravity":
        return AntigravityClient(model=model or "antigravity-local")

    valid = ", ".join(VALID_PROVIDERS)
    raise LLMError(f"Ukjend leverandør '{chosen}'. Gyldige val er: {valid}.")


__all__ = [
    "AntigravityClient",
    "ChatMessage",
    "ChatResponse",
    "GoogleGeminiClient",
    "ImageAttachment",
    "LLMClient",
    "LLMError",
    "OllamaClient",
    "OpenAICompatClient",
    "create_client",
]

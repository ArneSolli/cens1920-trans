"""Lokal Antigravity-klient som førebur strukturerte prompt-pakkar utan ekstern API-nøkkel."""

from __future__ import annotations

from py_scripts.llm.base import ChatMessage, ChatResponse, LLMClient


class AntigravityClient(LLMClient):
    """Returnerer eit strukturert prompt-sammendrag for direkte handsaming i Antigravity.

    Nyttig når du vil:
    - køyre og teste skript-logikken utan ekstern API-nøkkel eller kostnad,
    - sjå eksakt kva prompt skriptet byggjer før du sender til KIX / Google / Ollama,
    - la Antigravity-agenten lese utdata og gjere sjølve språkmodell-steget direkte.
    """

    def __init__(self, *, model: str = "antigravity-local") -> None:
        self.provider_name = "antigravity"
        self.model = model

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        lines: list[str] = [
            "=== ANTIGRAVITY PROMPT-PAKKE (ingen eksternt API-kall utført) ===",
        ]
        meta: list[str] = []
        if temperature is not None:
            meta.append(f"temperature={temperature}")
        if max_tokens is not None:
            meta.append(f"max_tokens={max_tokens}")
        if meta:
            lines.append(f"Parametrar: {', '.join(meta)}")

        for msg in messages:
            lines.append("")
            lines.append(f"[{msg.role.upper()}]")
            lines.append(msg.content)
            for img in msg.images:
                lines.append(f"[BILETE: {img.path} ({img.mime_type})]")

        text = "\n".join(lines)
        return ChatResponse(
            text=text,
            provider=self.provider_name,
            model=self.model,
            raw={
                "mode": "antigravity-prompt-bundle",
                "messages": [
                    {
                        "role": m.role,
                        "content": m.content,
                        "images": [str(img.path) for img in m.images],
                    }
                    for m in messages
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )

    def list_models(self) -> list[str]:
        return ["antigravity-local"]

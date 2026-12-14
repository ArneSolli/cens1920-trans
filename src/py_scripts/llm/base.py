"""Grunnklassar og HTTP-hjelpefunksjonar for alle LLM-leverandørar."""

from __future__ import annotations

import base64
import http.client
import json
import mimetypes
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


class LLMError(RuntimeError):
    """Feil ved kall mot ein LLM-leverandør."""


@dataclass(frozen=True)
class ImageAttachment:
    """Eit bilete klargjort for multimodale kall (KIX, Google API, Ollama, Antigravity)."""

    path: Path
    mime_type: str
    data_base64: str

    @classmethod
    def from_path(cls, path: Path | str) -> "ImageAttachment":
        img_path = Path(path).expanduser().resolve()
        if not img_path.is_file():
            raise LLMError(f"Fann ikkje biletfila: {img_path}")
        mime, _ = mimetypes.guess_type(img_path.name)
        mime_type = mime or "image/jpeg"
        encoded = base64.b64encode(img_path.read_bytes()).decode("ascii")
        return cls(path=img_path, mime_type=mime_type, data_base64=encoded)

    @property
    def data_url(self) -> str:
        return f"data:{self.mime_type};base64,{self.data_base64}"


@dataclass(frozen=True)
class ChatMessage:
    """Ei enkelt melding i ein samtale, med valfrie bilete."""

    role: str  # "system" | "user" | "assistant"
    content: str
    images: tuple[ImageAttachment, ...] = ()


@dataclass(frozen=True)
class ChatResponse:
    """Standardisert svar frå alle leverandørar."""

    text: str
    provider: str
    model: str
    usage: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


def http_json_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Send ein HTTP JSON-førespurnad med standardbiblioteket og returner dekoda JSON."""
    req_headers = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)

    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")

    request = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            detail = str(exc)
        excerpt = detail[:500] + ("..." if len(detail) > 500 else "")
        raise LLMError(f"HTTP {exc.code} frå {url}: {excerpt}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"Klarte ikkje kople til {url}: {exc.reason}") from exc
    except (http.client.HTTPException, TimeoutError, OSError) as exc:
        raise LLMError(f"Nettverks-/tilkoplingsfeil mot {url}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise LLMError(f"Ugyldig JSON-svar frå {url}: {exc}") from exc


class LLMClient(ABC):
    """Felles grensesnitt som alle leverandørar implementerer."""

    provider_name: str
    model: str

    @abstractmethod
    def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        """Send ei meldingsliste og få eit standardisert ChatResponse tilbake."""

    def chat(
        self,
        prompt: str,
        *,
        system: str | None = None,
        images: Sequence[Path | str | ImageAttachment] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        """Enkel hjelpemetode for eitt enkelt spørsmål med valfri systeminstruksjon og bilete."""
        attachments = tuple(
            img if isinstance(img, ImageAttachment) else ImageAttachment.from_path(img)
            for img in images
        )
        messages: list[ChatMessage] = []
        if system:
            messages.append(ChatMessage(role="system", content=system))
        messages.append(ChatMessage(role="user", content=prompt, images=attachments))
        return self.complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )

    def list_models(self) -> list[str]:
        """List tilgjengelege modellar dersom leverandøren støttar det."""
        return [self.model]

"""Einingstestar for felles LLM-klientlag (KIX, Google, Ollama, Antigravity)."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from py_scripts.config import Settings
from py_scripts.llm import (
    AntigravityClient,
    GoogleGeminiClient,
    LLMError,
    OllamaClient,
    OpenAICompatClient,
    create_client,
)
from py_scripts.llm.openai_compat import normalize_openai_base_url


def _make_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "project_root": Path("/tmp"),
        "default_provider": "ollama",
        "legacy_scripts_dir": None,
        "kix_base_url": "https://kix.example.uib.no",
        "kix_api_key": "kix-secret",
        "kix_model": "gpt-4o-mini",
        "google_api_key": "google-secret",
        "google_model": "gemini-2.5-flash",
        "ollama_base_url": "http://localhost:11434",
        "ollama_model": "llama3.2",
        "timeout_seconds": 30.0,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


class TestLLMClients(unittest.TestCase):
    def test_normalize_openai_base_url(self) -> None:
        self.assertEqual(
            normalize_openai_base_url("https://kix.example.uib.no"),
            "https://kix.example.uib.no/v1",
        )
        self.assertEqual(
            normalize_openai_base_url("https://kix.example.uib.no/v1/"),
            "https://kix.example.uib.no/v1",
        )
        self.assertEqual(
            normalize_openai_base_url("https://kix.example.uib.no/api/v1/chat/completions"),
            "https://kix.example.uib.no/api/v1",
        )

    def test_antigravity_client_formats_bundle(self) -> None:
        client = create_client("antigravity", settings=_make_settings())
        self.assertIsInstance(client, AntigravityClient)
        resp = client.chat("Oppsummer tekst", system="Ver kortfattad")
        self.assertEqual(resp.provider, "antigravity")
        self.assertIn("[SYSTEM]", resp.text)
        self.assertIn("Ver kortfattad", resp.text)
        self.assertIn("[USER]", resp.text)
        self.assertIn("Oppsummer tekst", resp.text)

    def test_kix_client_chat_and_models(self) -> None:
        client = create_client("kix", settings=_make_settings())
        self.assertIsInstance(client, OpenAICompatClient)

        fake_chat = {
            "model": "gpt-4o-mini",
            "choices": [{"message": {"role": "assistant", "content": "Hei frå KIX!"}}],
            "usage": {"total_tokens": 12},
        }
        with patch("py_scripts.llm.openai_compat.http_json_request", return_value=fake_chat) as mock_req:
            resp = client.chat("Hei", system="Svar på nynorsk")
            self.assertEqual(resp.text, "Hei frå KIX!")
            self.assertEqual(resp.provider, "kix")
            called_url = mock_req.call_args.args[0]
            self.assertEqual(called_url, "https://kix.example.uib.no/v1/chat/completions")
            headers = mock_req.call_args.kwargs["headers"]
            self.assertEqual(headers["Authorization"], "Bearer kix-secret")

    def test_google_client_chat_and_models(self) -> None:
        client = create_client("google", settings=_make_settings())
        self.assertIsInstance(client, GoogleGeminiClient)

        fake_resp = {
            "candidates": [{"content": {"parts": [{"text": "Hei frå Gemini!"}]}}],
            "usageMetadata": {"totalTokenCount": 10},
        }
        with patch("py_scripts.llm.google_api.http_json_request", return_value=fake_resp) as mock_req:
            resp = client.chat("Hei", system="Svar kort")
            self.assertEqual(resp.text, "Hei frå Gemini!")
            self.assertEqual(resp.provider, "google")
            called_url = mock_req.call_args.args[0]
            self.assertTrue(called_url.endswith("/models/gemini-2.5-flash:generateContent"))
            self.assertEqual(mock_req.call_args.kwargs["headers"]["x-goog-api-key"], "google-secret")

    def test_ollama_list_models(self) -> None:
        client = create_client("ollama", settings=_make_settings())
        self.assertIsInstance(client, OllamaClient)

        fake_tags = {"models": [{"name": "mistral:latest"}, {"name": "llama3.2:latest"}]}
        with patch("py_scripts.llm.ollama.http_json_request", return_value=fake_tags) as mock_req:
            models = client.list_models()
            self.assertEqual(models, ["llama3.2:latest", "mistral:latest"])
            self.assertEqual(mock_req.call_args.args[0], "http://localhost:11434/api/tags")

    def test_missing_kix_config_raises(self) -> None:
        with self.assertRaises(LLMError):
            create_client("kix", settings=_make_settings(kix_base_url="", kix_api_key=""))

    def test_multimodal_images_across_providers(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "skjema.jpg"
            img_path.write_bytes(b"\xff\xd8\xff\xe0test-jpeg")

            # Antigravity
            ag_resp = create_client("antigravity", settings=_make_settings()).chat(
                "Transkriber", images=[img_path]
            )
            self.assertIn("[BILETE:", ag_resp.text)
            self.assertIn("image/jpeg", ag_resp.text)

            # KIX / OpenAI-compatible
            fake_kix = {"choices": [{"message": {"content": "OK"}}]}
            with patch("py_scripts.llm.openai_compat.http_json_request", return_value=fake_kix) as m_kix:
                create_client("kix", settings=_make_settings()).chat("Transkriber", images=[img_path])
                sent_content = m_kix.call_args.kwargs["payload"]["messages"][0]["content"]
                self.assertEqual(sent_content[1]["type"], "image_url")
                self.assertTrue(sent_content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

            # Google Gemini
            fake_gem = {"candidates": [{"content": {"parts": [{"text": "OK"}]}}]}
            with patch("py_scripts.llm.google_api.http_json_request", return_value=fake_gem) as m_gem:
                create_client("google", settings=_make_settings()).chat("Transkriber", images=[img_path])
                parts = m_gem.call_args.kwargs["payload"]["contents"][0]["parts"]
                self.assertEqual(parts[1]["inlineData"]["mimeType"], "image/jpeg")
                self.assertTrue(len(parts[1]["inlineData"]["data"]) > 0)


if __name__ == "__main__":
    unittest.main()

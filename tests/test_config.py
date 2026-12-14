"""Einingstestar for konfigurasjon og .env-lasting."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from py_scripts.config import load_settings, parse_dotenv


class TestConfig(unittest.TestCase):
    def test_parse_dotenv_handles_comments_and_quotes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "\n".join(
                    [
                        "# Kommentar",
                        "KIX_BASE_URL='https://kix.example.uib.no/v1'",
                        'export GOOGLE_API_KEY="test-key-123"',
                        "OLLAMA_MODEL=llama3.2",
                    ]
                ),
                encoding="utf-8",
            )
            parsed = parse_dotenv(env_path)
            self.assertEqual(parsed["KIX_BASE_URL"], "https://kix.example.uib.no/v1")
            self.assertEqual(parsed["GOOGLE_API_KEY"], "test-key-123")
            self.assertEqual(parsed["OLLAMA_MODEL"], "llama3.2")

    def test_environ_overrides_dotenv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text(
                "DEFAULT_PROVIDER=kix\nKIX_BASE_URL=https://kix.uib.no\nKIX_API_KEY=from-file\n",
                encoding="utf-8",
            )
            cfg = load_settings(
                env_file=env_path,
                project_root=root,
                environ={"KIX_API_KEY": "from-env", "GEMINI_API_KEY": "gem-key"},
            )
            self.assertEqual(cfg.default_provider, "kix")
            self.assertEqual(cfg.kix_api_key, "from-env")
            self.assertEqual(cfg.google_api_key, "gem-key")
            self.assertTrue(cfg.is_provider_configured("kix")[0])
            self.assertTrue(cfg.is_provider_configured("google")[0])
            self.assertTrue(cfg.is_provider_configured("ollama")[0])
            self.assertTrue(cfg.is_provider_configured("antigravity")[0])


if __name__ == "__main__":
    unittest.main()

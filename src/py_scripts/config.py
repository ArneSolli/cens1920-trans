"""Konfigurasjon og lasting av .env-fil og miljøvariablar."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ProviderName = Literal["kix", "ntnu", "google", "ollama", "antigravity"]
VALID_PROVIDERS: tuple[str, ...] = ("kix", "ntnu", "google", "ollama", "antigravity")


def find_project_root(start: Path | None = None) -> Path:
    """Finn prosjektrota ved å leite oppover etter pyproject.toml."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    # Fallback til pakkeplasseringa (src/py_scripts/config.py -> prosjektrot)
    package_root = Path(__file__).resolve().parents[2]
    if (package_root / "pyproject.toml").is_file():
        return package_root
    return current


def parse_dotenv(path: Path) -> dict[str, str]:
    """Enkel, avhengigheitsfri .env-lesar (støttar kommentarar, enkle og doble hermeteikn)."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        values[key] = val
    return values


@dataclass(frozen=True)
class Settings:
    """Samlingspunkt for alle leverandør- og miljøinnstillingar."""

    project_root: Path
    default_provider: ProviderName
    legacy_scripts_dir: Path | None

    # KIX UiB
    kix_base_url: str
    kix_api_key: str
    kix_model: str

    # Google Gemini API
    google_api_key: str
    google_model: str

    # Ollama
    ollama_base_url: str
    ollama_model: str
    ollama_home_url: str = ""

    # KIX NTNU (brukar NTNU_API_KEY mot KIX_BASE_URL eller NTNU_BASE_URL)
    ntnu_base_url: str = ""
    ntnu_api_key: str = ""
    ntnu_model: str = "ntnu/Qwen/Qwen3.8-27B-FP8-instant"

    # Google Maps Geocoding API (for georeferering)
    google_maps_api_key: str = ""

    # Nettverk
    timeout_seconds: float = 120.0

    def is_provider_configured(self, provider: str) -> tuple[bool, str]:
        """Returner (ok, melding) for om ein leverandør er klar til bruk."""
        p = provider.lower()
        if p == "kix":
            missing = []
            if not self.kix_base_url:
                missing.append("KIX_BASE_URL")
            if not self.kix_api_key:
                missing.append("KIX_API_KEY")
            if missing:
                return False, f"Manglar {', '.join(missing)} i .env"
            return True, f"Klar ({self.kix_base_url}, modell: {self.kix_model})"
        if p == "ntnu":
            missing = []
            if not self.ntnu_base_url:
                missing.append("NTNU_BASE_URL/KIX_BASE_URL")
            if not self.ntnu_api_key:
                missing.append("NTNU_API_KEY")
            if missing:
                return False, f"Manglar {', '.join(missing)} i .env"
            return True, f"Klar ({self.ntnu_base_url}, modell: {self.ntnu_model})"
        if p == "google":
            if not self.google_api_key:
                return False, "Manglar GOOGLE_API_KEY (eller GEMINI_API_KEY) i .env"
            return True, f"Klar (modell: {self.google_model})"
        if p == "ollama":
            return True, f"Konfigurert ({self.ollama_base_url}, modell: {self.ollama_model})"
        if p == "antigravity":
            return True, "Klar (lokal Antigravity-modus utan ekstern API-nøkkel)"
        return False, f"Ukjend leverandør: {provider}"


def load_settings(
    env_file: Path | None = None,
    *,
    project_root: Path | None = None,
    environ: dict[str, str] | None = None,
) -> Settings:
    """Last innstillingar frå .env og miljøvariablar (miljøvariablar har prioritet)."""
    root = (project_root or find_project_root()).resolve()
    dotenv_path = env_file if env_file is not None else root / ".env"
    file_vars = parse_dotenv(dotenv_path)
    env_vars = dict(os.environ) if environ is None else dict(environ)

    def get(name: str, default: str = "") -> str:
        val = env_vars.get(name)
        if val is not None and val != "":
            return val
        return file_vars.get(name, default)

    raw_provider = get("DEFAULT_PROVIDER", "ollama").strip().lower()
    if raw_provider not in VALID_PROVIDERS:
        raw_provider = "ollama"

    raw_legacy = get("LEGACY_SCRIPTS_DIR", "").strip()
    if raw_legacy:
        legacy_dir: Path | None = Path(raw_legacy).expanduser()
        if not legacy_dir.is_absolute():
            legacy_dir = (root / legacy_dir).resolve()
    else:
        default_legacy = root / "legacy"
        legacy_dir = default_legacy if default_legacy.is_dir() else None

    google_key = get("GOOGLE_API_KEY") or get("GEMINI_API_KEY")
    google_maps_key = (
        get("GOOGLE_MAPS_API_KEY") or get("GEOREF_API") or get("GMAPS_API_KEY")
    )
    kix_key = get("KIX_API_KEY") or get("UIB_API_KEY")
    kix_url = get("KIX_BASE_URL", "https://models.api.uib.no/v1").strip().rstrip("/")
    ntnu_key = get("NTNU_API_KEY")
    ntnu_url = (get("NTNU_BASE_URL") or kix_url).strip().rstrip("/")
    ollama_url = (
        get("OLLAMA_BASE_URL") or get("OLLAMA_LOCAL_URL") or "http://localhost:11434"
    ).strip().rstrip("/")
    ollama_home_url = get("OLLAMA_HOME_URL", "").strip().rstrip("/")

    try:
        timeout = float(get("LLM_TIMEOUT_SECONDS", "120"))
    except ValueError:
        timeout = 120.0

    return Settings(
        project_root=root,
        default_provider=raw_provider,  # type: ignore[arg-type]
        legacy_scripts_dir=legacy_dir,
        kix_base_url=kix_url,
        kix_api_key=kix_key.strip(),
        kix_model=get("KIX_MODEL", "uib/qwen4-35b").strip(),
        ntnu_base_url=ntnu_url,
        ntnu_api_key=ntnu_key.strip(),
        ntnu_model=get("NTNU_MODEL", "ntnu/Qwen/Qwen3.8-27B-FP8-instant").strip(),
        google_maps_api_key=google_maps_key.strip(),
        google_api_key=google_key.strip(),
        google_model=get("GOOGLE_MODEL", "gemini-2.5-flash").strip(),
        ollama_base_url=ollama_url,
        ollama_model=get("OLLAMA_MODEL", "gemma4:12b").strip(),
        ollama_home_url=ollama_home_url,
        timeout_seconds=timeout,
    )

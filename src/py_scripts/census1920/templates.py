"""Lasting, promptbygging, JSON-uttrekking og validering av 1920-skjemamalar."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

REQUIRED_TEMPLATE_KEYS = ("meta", "prompt_reglar", "oppslag")
VALID_SIDETYPER = frozenset(
    {"skjema", "skilleark", "filmplakat", "blank", "arkivnotat", "korrespondanse", "kart", "ukjent"}
)


def load_template(path: Path) -> dict[str, Any]:
    """Les ein JSON-template frå disk."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Template i {path} må vere eit JSON-objekt.")
    return data


def validate_template_dict(data: dict[str, Any]) -> list[str]:
    """Valider at ein JSON-template følgjer v2.0-strukturen. Returnerer liste med feil."""
    errors: list[str] = []
    for key in REQUIRED_TEMPLATE_KEYS:
        if key not in data:
            errors.append(f"Manglar toppnøkkel '{key}'.")

    meta = data.get("meta")
    if isinstance(meta, dict):
        for req in ("id", "niva", "omrade", "skjemanavn", "versjon", "fysiske_oppslag"):
            if req not in meta:
                errors.append(f"meta manglar '{req}'.")
    else:
        errors.append("meta må vere eit objekt.")

    reglar = data.get("prompt_reglar")
    if not isinstance(reglar, list) or not reglar:
        errors.append("prompt_reglar må vere ei ikkje-tom liste.")

    oppslag = data.get("oppslag")
    if isinstance(oppslag, dict) and oppslag:
        declared = set((meta or {}).get("fysiske_oppslag") or [])
        actual = set(oppslag.keys())
        if declared and declared != actual:
            errors.append(
                f"meta.fysiske_oppslag ({sorted(declared)}) samsvarar ikkje med oppslag ({sorted(actual)})."
            )
        for name, spec in oppslag.items():
            if not isinstance(spec, dict):
                errors.append(f"oppslag.{name} må vere eit objekt.")
                continue
            if "beskrivelse" not in spec:
                errors.append(f"oppslag.{name} manglar 'beskrivelse'.")
            mal = spec.get("output_mal")
            if not isinstance(mal, dict):
                errors.append(f"oppslag.{name} manglar 'output_mal'-objekt.")
            else:
                for env_key in ("sidetype", "ekskluder", "oppslag", "data"):
                    if env_key not in mal:
                        errors.append(f"oppslag.{name}.output_mal manglar '{env_key}'.")
    else:
        errors.append("oppslag må vere eit ikkje-tomt objekt.")

    return errors


def build_transcription_prompts(
    template: dict[str, Any],
    oppslag: str,
    *,
    knr: str | None = None,
    extra_context: str | None = None,
) -> tuple[str, str]:
    """Bygg (system_prompt, user_prompt) for transkribering av eitt skanna skjemaoppslag."""
    meta = template["meta"]
    oppslag_map = template["oppslag"]
    if oppslag not in oppslag_map:
        valid = ", ".join(oppslag_map.keys())
        raise ValueError(
            f"Oppslag '{oppslag}' finst ikkje i template '{meta['id']}'. Gyldige: {valid}."
        )

    spec = oppslag_map[oppslag]
    reglar_text = "\n".join(f"- {r}" for r in template["prompt_reglar"])
    mal_json = json.dumps(spec["output_mal"], ensure_ascii=False, indent=2)

    system_prompt = (
        "Du er ein spesialist på transkribering av norsk handskrift og skanna skjema "
        "frå Folketellinga i Norge 1. desember 1920.\n"
        "Du returnerer ALLTID eitt enkelt, strengt gyldig JSON-objekt – aldri markdown-forklaringar "
        "eller kommentarar utanfor JSON-strukturen. "
        "For tabellsider med mange rader: skriv kompakt JSON utan unødvendige mellomrom eller innrykk "
        "slik at svaret ikkje blir avkutta."
    )

    context_lines = [
        f"Skjema: {meta['skjemanavn']} (template: {meta['id']}, oppslag: {oppslag})",
        f"Skildring av oppslaget: {spec['beskrivelse']}",
    ]
    if knr:
        context_lines.append(f"Kommunenummer (knr): {knr}")
    if extra_context:
        context_lines.append(f"Ekstra kontekst: {extra_context}")

    user_prompt = (
        "\n".join(context_lines)
        + "\n\nReglar:\n"
        + reglar_text
        + "\n\nFyll ut eksakt denne JSON-strukturen basert på biletet:\n"
        + mal_json
    )
    return system_prompt, user_prompt


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Trekk ut og pars eit JSON-objekt frå rått LLM-svar (handterer ```json-blokker)."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    elif not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        # Rydd opp i vanlege småfeil frå LLM (t.d. avsluttande komma før } eller ])
        repaired = re.sub(r",\s*([}\]])", r"\1", cleaned)
        parsed = json.loads(repaired)
    if not isinstance(parsed, dict):
        raise ValueError("JSON-svaret frå modellen må vere eit JSON-objekt på toppnivå.")
    return parsed


def validate_transcription_output(
    payload: dict[str, Any],
    template: dict[str, Any],
    oppslag: str,
) -> list[str]:
    """Valider transkribert JSON mot forventa template-oppslag."""
    errors: list[str] = []
    sidetype = payload.get("sidetype")
    if sidetype not in VALID_SIDETYPER:
        errors.append(f"Ugyldig sidetype: {sidetype!r}")

    ekskluder = payload.get("ekskluder")
    if not isinstance(ekskluder, bool):
        errors.append(f"'ekskluder' må vere bool (fekk {type(ekskluder).__name__}).")

    if ekskluder:
        return errors

    if "data" not in payload or not isinstance(payload["data"], dict):
        errors.append("'data' må vere eit JSON-objekt når ekskluder=false.")
        return errors

    expected_data = template["oppslag"][oppslag]["output_mal"]["data"]
    if isinstance(expected_data, dict):
        missing_keys = [k for k in expected_data if k not in payload["data"]]
        if missing_keys:
            errors.append(f"Manglar data-felt: {', '.join(missing_keys)}")

    return errors


def build_template_generation_prompts(
    *,
    template_id: str,
    niva: str,
    omrade: str,
    skjemanavn: str,
    oppslag_names: list[str],
    extra_instructions: str | None = None,
) -> tuple[str, str]:
    """Bygg (system_prompt, user_prompt) for å generere ein v2.0 JSON-template frå skjemabilete."""
    system_prompt = (
        "Du er ein arkiv- og skjemaekspert for Folketellinga 1920 i Norge. "
        "Oppgåva di er å analysere skanna JPG-bilete av eit skjema og generere ein komplett, "
        "strengt gyldig v2.0 JSON-template som kan brukast til automatisk transkribering.\n"
        "Returner KUN gyldig JSON utan tekst eller markdown utanfor JSON-objektet."
    )
    skeleton = {
        "meta": {
            "id": template_id,
            "niva": niva,
            "omrade": omrade,
            "skjemanr": None,
            "skjemanavn": skjemanavn,
            "versjon": "2.0",
            "fysiske_oppslag": oppslag_names,
        },
        "prompt_reglar": [
            "Returner KUN gyldig JSON utan tekst utanfor JSON-objektet.",
            "Bruk null for tomme felt.",
            "Dersom biletet er skilleark, filmplakat, blank side eller arkivnotat, set sidetype tilsvarande, ekskluder=true og data=null.",
        ],
        "oppslag": {
            op: {
                "beskrivelse": f"Skildring av {op}.",
                "output_mal": {
                    "sidetype": "skjema",
                    "ekskluder": False,
                    "oppslag": op,
                    "data": {},
                    "merknader": None,
                },
            }
            for op in oppslag_names
        },
    }
    user_prompt = (
        f"Analyser dei vedlagde skjemabileta ({len(oppslag_names)} oppslag: {', '.join(oppslag_names)}) "
        "og fyll ut alle felt på skjemaet med norske snake_case-feltnamn, lister av rader der det er tabellar, "
        "og tydelege prompt_reglar.\n"
        + (f"\nEkstra instruksjonar: {extra_instructions}\n" if extra_instructions else "")
        + "\nBruk eksakt denne toppstrukturen:\n"
        + json.dumps(skeleton, ensure_ascii=False, indent=2)
    )
    return system_prompt, user_prompt


def generate_template_from_images(
    client: Any,
    images: list[Path],
    *,
    template_id: str,
    niva: str,
    omrade: str = "felles",
    skjemanavn: str | None = None,
    oppslag_names: list[str] | None = None,
    extra_instructions: str | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Generer og valider ein v2.0 JSON-template frå eitt eller fleire skjemabilete via LLM/VLM."""
    if not images:
        raise ValueError("Minst eitt JPG-bilete må oppgjevast.")
    for img in images:
        if not img.is_file():
            raise FileNotFoundError(f"Fann ikkje bilete: {img}")

    oppslag = oppslag_names or (["standard"] if len(images) == 1 else [f"oppslag_{i+1}" for i in range(len(images))])
    sys_p, usr_p = build_template_generation_prompts(
        template_id=template_id,
        niva=niva,
        omrade=omrade,
        skjemanavn=skjemanavn or template_id,
        oppslag_names=oppslag,
        extra_instructions=extra_instructions,
    )
    resp = client.chat(
        messages=[
            {"role": "system", "content": sys_p},
            {"role": "user", "content": usr_p},
        ],
        images=images,
        temperature=0.0,
        max_tokens=4096,
    )
    tmpl = extract_json_object(resp.text)
    errs = validate_template_dict(tmpl)
    if errs:
        raise ValueError(f"Generert template feila validering: {'; '.join(errs)}")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(tmpl, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return tmpl

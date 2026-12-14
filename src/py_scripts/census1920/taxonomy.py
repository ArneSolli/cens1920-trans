"""Taksonomi og reglar for 1920-folketeljinga (by/land, nivåkode, Nord-Norge 17a/17b)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from py_scripts.config import find_project_root

AreaType = Literal["by", "land"]

NORD_17AB_PREFIXES: frozenset[str] = frozenset({"04", "16", "17", "18", "19", "20"})

BY_LEVELS: tuple[str, ...] = (
    "01hovedliste",
    "02kretsliste",
    "03husliste",
    "04hushaldsliste",
    "05personseddel",
    "07skipsliste",
    "08korrespondanse",
    "09sammendrag",
)

LAND_LEVELS: tuple[str, ...] = (
    "01hovedliste",
    "02kretsliste",
    "04husoghushald",
    "05personseddel",
    "07skipsliste",
    "08korrespondanse",
    "09sammendrag",
    "10kart",
)

LEVEL_ALIASES: dict[str, str] = {
    "01hovedliste": "01hovedliste",
    "hovedliste": "01hovedliste",
    "hovedlister": "01hovedliste",
    "hovedlis": "01hovedliste",
    "original hovedliste": "01hovedliste",
    "korrigert hovedliste": "01hovedliste",
    "hovedliste med vedlegg": "01hovedliste",
    "tillegg til hovedlista": "01hovedliste",
    "01_02_blanda": "01_02_blanda",
    "hoved- og kretslister": "01_02_blanda",
    "02kretsliste": "02kretsliste",
    "kretsliste": "02kretsliste",
    "kretslister": "02kretsliste",
    "kretslis": "02kretsliste",
    "rekonstruerte kretslister": "02kretsliste",
    "originale kretslister": "02kretsliste",
    "korrigerte kretslister": "02kretsliste",
    "03husliste": "03husliste",
    "husliste": "03husliste",
    "huslister": "03husliste",
    "03_04_by_blanda": "03_04_by_blanda",
    "huslister og husholdningslister": "03_04_by_blanda",
    "04hushaldsliste": "04hushaldsliste",
    "hushaldsliste": "04hushaldsliste",
    "husholdningsliste": "04hushaldsliste",
    "husholdningslister": "04hushaldsliste",
    "husholdn": "04hushaldsliste",
    "04husoghushald": "04husoghushald",
    "husoghushald": "04husoghushald",
    "husoghhl": "04husoghushald",
    "hus- og husholdningslister": "04husoghushald",
    "hus- og husholdningsliste": "04husoghushald",
    "hus og husholdningslister": "04husoghushald",
    "05personseddel": "05personseddel",
    "personseddel": "05personseddel",
    "personsedler": "05personseddel",
    "personse": "05personseddel",
    "person": "05personseddel",
    "07skipsliste": "07skipsliste",
    "skipsliste": "07skipsliste",
    "skipslister": "07skipsliste",
    "skibsliste": "07skipsliste",
    "skipslis": "07skipsliste",
    "08korrespondanse": "08korrespondanse",
    "korrespondanse": "08korrespondanse",
    "korespondanse": "08korrespondanse",
    "notat": "08korrespondanse",
    "notater": "08korrespondanse",
    "notatside": "08korrespondanse",
    "notatsider": "08korrespondanse",
    "anmerkninger": "08korrespondanse",
    "merknad til tellinga": "08korrespondanse",
    "vedlegg": "08korrespondanse",
    "09sammendrag": "09sammendrag",
    "sammendrag": "09sammendrag",
    "sammendr": "09sammendrag",
    "hovedsammendrag": "09sammendrag",
    "statistikk": "09sammendrag",
    "10kart": "10kart",
    "kart": "10kart",
    "kart over tellingskretsene": "10kart",
    "90diverse": "90diverse",
}


def normalize_knr(knr: str) -> str:
    """Normaliser kommunenummer til 4 siffer (t.d. '204' -> '0204')."""
    digits = re.sub(r"\D", "", str(knr))
    if not digits or len(digits) > 4:
        raise ValueError(f"Ugyldig kommunenummer: {knr!r}")
    return digits.zfill(4)


def is_by(knr: str) -> bool:
    """By er definert ved at dei to siste siffra i 4-sifra kommunenummer er 01–09."""
    code = normalize_knr(knr)
    suffix = int(code[2:])
    return 1 <= suffix <= 9


def area_type(knr: str) -> AreaType:
    """Returner 'by' eller 'land' for eit 4-sifra kommunenummer."""
    return "by" if is_by(knr) else "land"


def uses_nord_17ab(knr: str) -> bool:
    """Returner True dersom kommunen ligg i fylke med spm 17a/17b (04, 16, 17, 18, 19, 20)."""
    code = normalize_knr(knr)
    return code[:2] in NORD_17AB_PREFIXES


def normalize_level(
    folder_or_name: str,
    knr: str | None = None,
    *,
    allow_diverse: bool = False,
) -> str:
    """Normaliser mappenamn eller Digitalarkivet-Listetype til standard nivåkode."""
    cleaned = folder_or_name.strip().lower()
    if not cleaned:
        if allow_diverse:
            return "90diverse"
        raise ValueError("Tom skjematype/Listetype.")

    # 1. Direkte oppslag
    if cleaned in LEVEL_ALIASES:
        level = LEVEL_ALIASES[cleaned]
    else:
        compact = re.sub(r"[\s_\-]+", "", cleaned)
        if compact in LEVEL_ALIASES:
            level = LEVEL_ALIASES[compact]
        # 2. Mønstergjenkjenning for alle variantane i scanrefs.csv
        elif cleaned.startswith("hoved- og kretslister"):
            level = "01_02_blanda"
        elif "hus- og husholdningslister" in cleaned:
            level = "04husoghushald"
        elif cleaned.startswith("huslister og husholdningslister"):
            level = "03_04_by_blanda"
        elif cleaned.startswith("personsedler"):
            level = "05personseddel"
        elif cleaned.startswith("kretslister") or cleaned.startswith("kretsliste"):
            level = "02kretsliste"
        elif cleaned.startswith("hovedliste"):
            level = "01hovedliste"
        elif cleaned.startswith("skipslis") or cleaned.startswith("skibslis"):
            level = "07skipsliste"
        elif cleaned.startswith("kart"):
            level = "10kart"
        elif (
            cleaned.startswith("korrespondanse")
            or cleaned.startswith("korespondanse")
            or cleaned.startswith("brev ")
            or cleaned.startswith("notat")
        ):
            level = "08korrespondanse"
        elif "sammendrag" in cleaned:
            level = "09sammendrag"
        elif allow_diverse:
            level = "90diverse"
        else:
            raise ValueError(f"Ukjend skjematype/mappenamn: {folder_or_name!r}")

    # Sikre rett hushaldstype om ein berre skreiv 'husholdningslister' i ein landkommune
    if knr and not is_by(knr) and level == "04hushaldsliste":
        return "04husoghushald"
    return level


def resolve_template_id(knr: str, level: str) -> str:
    """Finn eksakt template-ID for gitt kommunenummer og nivåkode."""
    code = normalize_knr(knr)
    norm_level = normalize_level(level, knr=code)
    area = area_type(code)

    if norm_level == "09sammendrag":
        return "09sammendrag"
    if norm_level == "07skipsliste":
        return "07skipsliste"
    if norm_level == "08korrespondanse":
        return "08korrespondanse"
    if norm_level in {"01_02_blanda", "03_04_by_blanda", "10kart", "90diverse"}:
        raise ValueError(
            f"Nivå '{norm_level}' krev sideklassifisering eller eigen handsaming (ingen enkelt fast template)."
        )

    if norm_level == "05personseddel":
        if area == "by":
            return "05personseddel_by"
        if uses_nord_17ab(code):
            return "05personseddel_land_nord"
        return "05personseddel_land"

    if norm_level in {"03husliste", "04hushaldsliste"}:
        return f"{norm_level}_by"
    if norm_level == "04husoghushald":
        return "04husoghushald_land"

    return f"{norm_level}_{area}"


def default_templates_dir(project_root: Path | None = None) -> Path:
    root = project_root or find_project_root()
    return root / "templates" / "census1920"


def resolve_template_path_by_id(
    template_id: str,
    *,
    templates_dir: Path | None = None,
) -> Path:
    """Returner full filsti til ein namngitt JSON-template (t.d. frå visuell klassifisering)."""
    base = templates_dir or default_templates_dir()
    path = base / f"{template_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Fann ikkje JSON-template '{template_id}.json' i {base}.")
    return path


def resolve_template_path(
    knr: str,
    level: str,
    *,
    templates_dir: Path | None = None,
) -> Path:
    """Returner full filsti til rett JSON-template."""
    template_id = resolve_template_id(knr, level)
    try:
        return resolve_template_path_by_id(template_id, templates_dir=templates_dir)
    except FileNotFoundError as exc:
        base = templates_dir or default_templates_dir()
        raise FileNotFoundError(
            f"Fann ikkje JSON-template '{template_id}.json' i {base} (knr={knr}, level={level})."
        ) from exc

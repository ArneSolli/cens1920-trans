"""Enkel biletgeometri-analyse og LLM-basert side-/oppslagsklassifisering."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from py_scripts.census1920.templates import extract_json_object
from py_scripts.llm import LLMClient

EXCLUDED_SIDETYPER = frozenset({"skilleark", "filmplakat", "blank", "arkivnotat", "korrespondanse"})

SOF_MARKERS = frozenset(
    {
        0xC0, 0xC1, 0xC2, 0xC3,
        0xC5, 0xC6, 0xC7,
        0xC9, 0xCA, 0xCB,
        0xCD, 0xCE, 0xCF,
    }
)


def read_jpeg_size(path: Path) -> tuple[int, int]:
    """Les (breidde, høgde) i pikslar direkte frå JPEG-header utan Pillow."""
    data = path.read_bytes()
    if len(data) < 4 or data[0:2] != b"\xff\xd8":
        raise ValueError(f"Ikkje ei gyldig JPEG-fil: {path}")

    i = 2
    n = len(data)
    while i < n:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if i + 2 > n:
            break
        seg_len = struct.unpack(">H", data[i : i + 2])[0]
        if marker in SOF_MARKERS:
            if i + 7 > n:
                break
            height, width = struct.unpack(">HH", data[i + 3 : i + 7])
            return width, height
        i += seg_len
    raise ValueError(f"Fann ikkje biletstorleik i JPEG-header: {path}")


@dataclass(frozen=True)
class ImageGeometry:
    """Enkel bildegeometri som hjelper med å skilje strimmel, enkeltside og A3-oppslag."""

    width: int
    height: int
    aspect_ratio: float
    layout_hint: str
    estimated_sammendrag_columns: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "aspect_ratio": round(self.aspect_ratio, 3),
            "layout_hint": self.layout_hint,
            "estimated_sammendrag_columns": self.estimated_sammendrag_columns,
        }


def inspect_image_geometry(path: Path) -> ImageGeometry:
    """Analyser breidde/høgde-forhold for eit digitalisert 1920-bilete."""
    width, height = read_jpeg_size(path)
    ratio = width / height if height else 0.0

    if ratio < 0.45:
        layout_hint = "smal_strimmel"
        est_cols: int | None = 1
    elif ratio < 0.92:
        layout_hint = "portrett_enkeltside"
        est_cols = 2
    elif ratio <= 1.15:
        layout_hint = "kvadratisk"
        est_cols = 2
    else:
        layout_hint = "landskap_oppslag"
        est_cols = 4 if ratio > 1.35 else 2

    return ImageGeometry(
        width=width,
        height=height,
        aspect_ratio=ratio,
        layout_hint=layout_hint,
        estimated_sammendrag_columns=est_cols,
    )


@dataclass(frozen=True)
class ClassificationResult:
    """Resultat frå enkel klassifisering av eit skanna bilete."""

    sidetype: str
    ekskluder: bool
    oppslag: str | None
    skjemanr: int | None
    har_17ab: bool | None
    begrunnelse: str
    geometry: ImageGeometry

    def to_dict(self) -> dict[str, Any]:
        return {
            "sidetype": self.sidetype,
            "ekskluder": self.ekskluder,
            "oppslag": self.oppslag,
            "skjemanr": self.skjemanr,
            "har_17ab": self.har_17ab,
            "begrunnelse": self.begrunnelse,
            "geometry": self.geometry.to_dict(),
        }


def build_classification_prompts(
    *,
    geometry: ImageGeometry,
    knr: str | None = None,
    expected_level: str | None = None,
) -> tuple[str, str]:
    """Lag eit kompakt prompt for å klassifisere sidetype og fysisk oppslag (4+1 vs 2+3 osb.)."""
    system = (
        "Du klassifiserer skanna bilete frå Folketellinga i Norge 1920. "
        "Returner KUN eitt gyldig JSON-objekt utan ekstra tekst."
    )
    hints = [
        f"Biletgeometri: {geometry.width}x{geometry.height} px (forhold {geometry.aspect_ratio:.2f}, hint: {geometry.layout_hint})"
    ]
    if knr:
        hints.append(f"Kommunenummer: {knr}")
    if expected_level:
        hints.append(f"Forventa nivå frå mappestruktur: {expected_level}")

    user = (
        "\n".join(hints)
        + "\n\nBestem kva slags side biletet viser, og returner eksakt denne JSON-strukturen:\n"
        + "{\n"
        + '  "sidetype": "skjema | skilleark | filmplakat | blank | arkivnotat | korrespondanse | ukjent",\n'
        + '  "ekskluder": false,\n'
        + '  "skjemanr": null,\n'
        + '  "oppslag": "side_1 | side_2 | side_4 | side_2_3 | oppslag_4_1 | oppslag_2_3 | standard | null",\n'
        + '  "har_17ab": null,\n'
        + '  "begrunnelse": "Kort 1-setnings forklaring"\n'
        + "}\n\n"
        + "Retningslinjer:\n"
        + "- Set ekskluder=true for skilleark ('TELLINGSKRETS ...'), filmplakatar ('STATSARKIVET ...'), blanke sider, maskinskrivne arkivnotat ('Ordnet 1978') og korrespondanse.\n"
        + "- For Skjema 2 (Husholdningsliste), Skjema 3 (Husliste) og Skjema 4 (Hus- og husholdningsliste): "
        + "dersom framsida med riksvåpen står til høgre og side 4 til venstre, bruk 'oppslag_4_1'; "
        + "dersom innersidene (side 2 og 3) visest, bruk 'oppslag_2_3'.\n"
        + "- For Skjema 5 (Kretsliste) og Skjema 6 (Hovedliste): bruk 'side_1', 'side_2', 'side_2_3' (dobbeltside) eller 'side_4'.\n"
        + "- For Skjema 1 (Personseddel): bruk 'side_1' (spm 1–8) eller 'side_2' (spm 9–16b/17b), og set har_17ab=true dersom spm 17a/17b står trykt på side 2 (elles false på side 2, null på andre sider).\n"
        + "- For samandragsstrimmel/kontrollark (09sammendrag): bruk 'standard'."
    )
    return system, user


def classify_image(
    image_path: Path,
    client: LLMClient,
    *,
    knr: str | None = None,
    expected_level: str | None = None,
) -> ClassificationResult:
    """Klassifiser eitt digitalisert 1920-bilete før transkribering."""
    geometry = inspect_image_geometry(image_path)
    system, user = build_classification_prompts(
        geometry=geometry,
        knr=knr,
        expected_level=expected_level,
    )
    resp = client.chat(
        user,
        system=system,
        images=[image_path],
        temperature=0.0,
        json_mode=True,
    )

    if client.provider_name == "antigravity":
        return ClassificationResult(
            sidetype="ukjent",
            ekskluder=False,
            oppslag=None,
            skjemanr=None,
            har_17ab=None,
            begrunnelse="Antigravity prompt-pakke (ingen eksternt API-kall utført).",
            geometry=geometry,
        )

    parsed = extract_json_object(resp.text)
    sidetype = str(parsed.get("sidetype") or "ukjent").strip().lower()
    if expected_level == "08korrespondanse" and sidetype == "korrespondanse":
        ekskluder = False
    else:
        ekskluder = bool(parsed.get("ekskluder")) or sidetype in EXCLUDED_SIDETYPER
    oppslag = parsed.get("oppslag")
    if isinstance(oppslag, str):
        oppslag = oppslag.strip() or None
        if oppslag == "null":
            oppslag = None

    skjemanr = parsed.get("skjemanr")
    if isinstance(skjemanr, str) and skjemanr.isdigit():
        skjemanr = int(skjemanr)
    elif not isinstance(skjemanr, int):
        skjemanr = None

    har_17ab = parsed.get("har_17ab")
    if not isinstance(har_17ab, bool):
        har_17ab = None

    return ClassificationResult(
        sidetype=sidetype,
        ekskluder=ekskluder,
        oppslag=oppslag,
        skjemanr=skjemanr,
        har_17ab=har_17ab,
        begrunnelse=str(parsed.get("begrunnelse") or ""),
        geometry=geometry,
    )

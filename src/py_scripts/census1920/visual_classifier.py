"""Rask, reint biletbasert klassifiserar utan språkmodell (geometri + papirtone + 64x64 miniatyrkorrelasjon).

Laga for å skalere til millionar av skanna 1920-bilete på vanleg CPU (fleire hundre bilete/sekund).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from PIL import Image, ImageFilter
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Pillow er påkravd for FastVisualClassifier. Installer med: pip install -e '.[vision]'"
    ) from exc

from py_scripts.census1920.classify import ImageGeometry, inspect_image_geometry
from py_scripts.census1920.taxonomy import area_type, normalize_level, resolve_template_id
from py_scripts.config import find_project_root

THUMB_W = 64
THUMB_H = 64
BORDER_CROP_FRAC = 0.025
DARK_BORDER_LUMA = 75.0
DARK_BORDER_MIN_PAPER_FRAC = 0.35


def _crop_dark_borders(rgb: Image.Image) -> Image.Image:
    """Trim svarte skannerkantar rundt sjølve papiret før 64x64-signatur og kontrastmål."""
    w, h = rgb.size
    if w < 16 or h < 16:
        return rgb
    gray = rgb.convert("L")
    raw = gray.tobytes()

    def _row_has_paper(y: int) -> bool:
        off = y * w
        row = raw[off : off + w]
        bright = sum(1 for v in row if v > DARK_BORDER_LUMA)
        return (bright / w) >= DARK_BORDER_MIN_PAPER_FRAC

    def _col_has_paper(x: int, y0: int, y1: int) -> bool:
        span = max(1, y1 - y0)
        bright = sum(1 for y in range(y0, y1) if raw[y * w + x] > DARK_BORDER_LUMA)
        return (bright / span) >= DARK_BORDER_MIN_PAPER_FRAC

    top = 0
    while top < h // 3 and not _row_has_paper(top):
        top += 1
    bottom = h - 1
    while bottom > (2 * h) // 3 and not _row_has_paper(bottom):
        bottom -= 1

    y0, y1 = top, bottom + 1
    left = 0
    while left < w // 3 and not _col_has_paper(left, y0, y1):
        left += 1
    right = w - 1
    while right > (2 * w) // 3 and not _col_has_paper(right, y0, y1):
        right -= 1

    bw = right - left + 1
    bh = bottom - top + 1
    if bw < 16 or bh < 16:
        return rgb

    # Liten indre margin (2.5%) for å unngå perforeringskant og papirskugge
    mx = max(1, int(bw * BORDER_CROP_FRAC))
    my = max(1, int(bh * BORDER_CROP_FRAC))
    if bw > 2 * mx + 8 and bh > 2 * my + 8:
        return rgb.crop((left + mx, top + my, right + 1 - mx, bottom + 1 - my))
    return rgb.crop((left, top, right + 1, bottom + 1))


@dataclass(frozen=True)
class VisualFeatures:
    """Kompakt visuell signatur for eitt digitalisert 1920-bilete."""

    geometry: ImageGeometry
    paper_luma: float          # 90-persentil lysstyrke (papirbakgrunn)
    mean_luma: float           # Gjennomsnittleg lysstyrke
    std_luma: float            # Standardavvik i lysstyrke
    paper_warmth: float        # Gjennomsnittleg (R - B) på lyse bakgrunnspikslar (gulna 1920-papir vs. kvitt A4)
    dark_ratio: float          # Del pikslar tydeleg mørkare enn papiret (luma < paper_luma - 18)
    bottom_mean_ink: float     # Gjennomsnittleg blekk-intensitet i nedste halvdel (y >= 0.50)
    q17_band_mean_ink: float   # Gjennomsnittleg blekk-intensitet i 17a/17b-sona (y in [0.80, 0.92])
    thumb_norm: tuple[float, ...]     # Null-sentrert, L2-normalisert 64x64 blekk-vektor
    row_proj_norm: tuple[float, ...]  # L2-normalisert horisontal projeksjon (64 verdiar)
    col_proj_norm: tuple[float, ...]  # L2-normalisert vertikal projeksjon (64 verdiar)


def _normalize_vector(vals: list[float]) -> tuple[float, ...]:
    n = len(vals)
    if n == 0:
        return ()
    mean = sum(vals) / n
    centered = [v - mean for v in vals]
    norm = math.sqrt(sum(v * v for v in centered))
    if norm < 1e-9:
        return tuple(0.0 for _ in vals)
    inv = 1.0 / norm
    return tuple(v * inv for v in centered)


def _dot(a: tuple[float, ...] | list[float], b: tuple[float, ...] | list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def extract_visual_features(path: Path) -> VisualFeatures:
    """Ekstraher geometri, papirtone, blekk-statistikk og 64x64-signatur med libjpeg draft-dekoding."""
    geometry = inspect_image_geometry(path)

    with Image.open(path) as img:
        # libjpeg-turbo 1/8 IDCT-nedskalering under sjølve JPEG-dekodinga (mykje raskare!)
        try:
            img.draft("RGB", (THUMB_W * 2, THUMB_H * 2))
        except Exception:
            pass
        rgb = img.convert("RGB")
        rgb = _crop_dark_borders(rgb)
        small_rgb = rgb.resize((THUMB_W, THUMB_H), Image.Resampling.BILINEAR)
        small_l = small_rgb.convert("L")
        # Lokal bakgrunnssubtraksjon fjernar ujamn skannarbelysning/vignettering og gjev
        # forskyvingsrobust signatur på trykt tekst, linjer og riksvåpen.
        ink_fg = small_l.filter(ImageFilter.GaussianBlur(radius=1.2)).tobytes()
        ink_bg = small_l.filter(ImageFilter.GaussianBlur(radius=6.0)).tobytes()

    raw_bytes = small_rgb.tobytes()
    n_pix = THUMB_W * THUMB_H

    lumas: list[float] = []
    warmths: list[float] = []
    for off in range(0, len(raw_bytes), 3):
        r = raw_bytes[off]
        g = raw_bytes[off + 1]
        b = raw_bytes[off + 2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        lumas.append(y)
        if y > 160.0:
            warmths.append(float(r - b))

    sorted_luma = sorted(lumas)
    paper_luma = sorted_luma[int(0.90 * (n_pix - 1))]
    mean_luma = sum(lumas) / n_pix
    var_luma = sum((v - mean_luma) ** 2 for v in lumas) / n_pix
    std_luma = math.sqrt(var_luma)
    paper_warmth = (sum(warmths) / len(warmths)) if warmths else 0.0

    # Blekk-intensitet (lokal kontrast for 64x64-signatur; global relativt papir for q17/botn-statistikk)
    dark_thresh = max(32.0, paper_luma - 18.0)
    ink: list[float] = []
    dark_count = 0
    bottom_ink_sum = 0.0
    bottom_total = 0
    q17_ink_sum = 0.0
    q17_total = 0

    row_sums = [0.0] * THUMB_H
    col_sums = [0.0] * THUMB_W

    q17_y0 = int(0.80 * THUMB_H)
    q17_y1 = int(0.92 * THUMB_H)
    q17_x0 = int(0.06 * THUMB_W)
    q17_x1 = int(0.90 * THUMB_W)

    for idx, y in enumerate(lumas):
        row = idx // THUMB_W
        col = idx % THUMB_W
        local_ink = max(0.0, float(ink_bg[idx]) - float(ink_fg[idx]))
        global_ink = max(0.0, paper_luma - y)
        ink.append(local_ink)
        row_sums[row] += local_ink
        col_sums[col] += local_ink

        if y < dark_thresh:
            dark_count += 1
        if row >= THUMB_H // 2:
            bottom_total += 1
            bottom_ink_sum += global_ink
        if q17_y0 <= row < q17_y1 and q17_x0 <= col < q17_x1:
            q17_total += 1
            q17_ink_sum += global_ink

    return VisualFeatures(
        geometry=geometry,
        paper_luma=paper_luma,
        mean_luma=mean_luma,
        std_luma=std_luma,
        paper_warmth=paper_warmth,
        dark_ratio=dark_count / n_pix,
        bottom_mean_ink=bottom_ink_sum / max(1, bottom_total),
        q17_band_mean_ink=q17_ink_sum / max(1, q17_total),
        thumb_norm=_normalize_vector(ink),
        row_proj_norm=_normalize_vector(row_sums),
        col_proj_norm=_normalize_vector(col_sums),
    )


@dataclass(frozen=True)
class VisualPrototype:
    """Ein referanse-prototyp for eit (template_id, oppslag)-par."""

    template_id: str
    level: str
    area: str
    oppslag: str
    aspect_ratio: float
    thumb_norm: tuple[float, ...]
    row_proj_norm: tuple[float, ...]
    col_proj_norm: tuple[float, ...]
    source_sample: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "template_id": self.template_id,
            "level": self.level,
            "area": self.area,
            "oppslag": self.oppslag,
            "aspect_ratio": round(self.aspect_ratio, 4),
            "thumb_norm": [round(v, 5) for v in self.thumb_norm],
            "row_proj_norm": [round(v, 5) for v in self.row_proj_norm],
            "col_proj_norm": [round(v, 5) for v in self.col_proj_norm],
            "source_sample": self.source_sample,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VisualPrototype":
        return cls(
            template_id=data["template_id"],
            level=data["level"],
            area=data["area"],
            oppslag=data["oppslag"],
            aspect_ratio=float(data["aspect_ratio"]),
            thumb_norm=tuple(float(v) for v in data["thumb_norm"]),
            row_proj_norm=tuple(float(v) for v in data["row_proj_norm"]),
            col_proj_norm=tuple(float(v) for v in data["col_proj_norm"]),
            source_sample=str(data.get("source_sample", "")),
        )


@dataclass(frozen=True)
class VisualClassification:
    """Resultat frå rask, LLM-fri biletklassifisering."""

    sidetype: str
    ekskluder: bool
    template_id: str | None
    oppslag: str | None
    har_17ab: bool | None
    score: float
    margin: float
    second_best: str | None
    needs_review: bool
    reason: str
    geometry: ImageGeometry
    paper_luma: float | None = None
    paper_warmth: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sidetype": self.sidetype,
            "ekskluder": self.ekskluder,
            "template_id": self.template_id,
            "oppslag": self.oppslag,
            "har_17ab": self.har_17ab,
            "score": round(self.score, 4),
            "margin": round(self.margin, 4),
            "second_best": self.second_best,
            "needs_review": self.needs_review,
            "reason": self.reason,
            "geometry": self.geometry.to_dict(),
            "paper_luma": round(self.paper_luma, 1) if self.paper_luma is not None else None,
            "paper_warmth": round(self.paper_warmth, 1) if self.paper_warmth is not None else None,
        }


def _manifest_pages_to_oppslag(level: str, pages: str) -> str:
    if level in {"08korrespondanse", "09sammendrag"}:
        return "standard"
    if pages == "4+1":
        return "oppslag_4_1"
    if pages == "2+3":
        if level in {"03husliste", "04hushaldsliste", "04husoghushald"}:
            return "oppslag_2_3"
        return "side_2_3"
    if pages in {"1", "2", "4"}:
        return f"side_{pages}"
    return "standard"


def build_prototype_library(manifest_path: Path) -> list[VisualPrototype]:
    """Bygg prototype-bibliotek frå manifest.json i data/schema_samples/."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent
    prototypes: list[VisualPrototype] = []

    for sample in manifest.get("samples") or []:
        if sample.get("area") == "meta":
            continue
        img_path = base / sample["local"]
        if not img_path.is_file():
            continue
        feats = extract_visual_features(img_path)
        tid = resolve_template_id(sample["knr"], sample["level"])
        oppslag = _manifest_pages_to_oppslag(sample["level"], sample["pages"])
        prototypes.append(
            VisualPrototype(
                template_id=tid,
                level=sample["level"],
                area=sample["area"],
                oppslag=oppslag,
                aspect_ratio=feats.geometry.aspect_ratio,
                thumb_norm=feats.thumb_norm,
                row_proj_norm=feats.row_proj_norm,
                col_proj_norm=feats.col_proj_norm,
                source_sample=sample["local"],
            )
        )
    return prototypes


def save_prototype_library(prototypes: list[VisualPrototype], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "1.0",
        "thumb_size": [THUMB_W, THUMB_H],
        "count": len(prototypes),
        "prototypes": [p.to_dict() for p in prototypes],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load_prototype_library(path: Path | None = None) -> list[VisualPrototype]:
    lib_path = path or (find_project_root() / "data" / "visual_prototypes.json")
    data = json.loads(lib_path.read_text(encoding="utf-8"))
    return [VisualPrototype.from_dict(item) for item in data["prototypes"]]


def similarity_score(feats: VisualFeatures, proto: VisualPrototype) -> float:
    """Kombinert likskap: 64x64 2D-korrelasjon + horisontal/vertikal projeksjon + aspektstraff."""
    s_2d = _dot(feats.thumb_norm, proto.thumb_norm)
    s_row = _dot(feats.row_proj_norm, proto.row_proj_norm)
    s_col = _dot(feats.col_proj_norm, proto.col_proj_norm)
    aspect_diff = abs(feats.geometry.aspect_ratio - proto.aspect_ratio)
    aspect_penalty = min(0.5, aspect_diff * 0.6)
    return 0.75 * s_2d + 0.20 * s_row + 0.05 * s_col - aspect_penalty


_DEFAULT_CLASSIFIER_CACHE: dict[Path, "FastVisualClassifier"] = {}


def get_default_classifier(prototypes_path: Path | None = None) -> "FastVisualClassifier":
    """Returner ein cacha FastVisualClassifier slik at prototypar ikkje blir lesne for kvart bilete."""
    lib_path = (prototypes_path or (find_project_root() / "data" / "visual_prototypes.json")).resolve()
    cached = _DEFAULT_CLASSIFIER_CACHE.get(lib_path)
    if cached is None:
        cached = FastVisualClassifier(load_prototype_library(lib_path))
        _DEFAULT_CLASSIFIER_CACHE[lib_path] = cached
    return cached


class FastVisualClassifier:
    """Null-LLM klassifiserar for skilleark/blanke + oppslag (4+1 vs 2+3, side 1 vs 2, 17a/17b)."""

    def __init__(self, prototypes: list[VisualPrototype]) -> None:
        self.prototypes = prototypes

    @classmethod
    def from_default(cls) -> "FastVisualClassifier":
        return cls(load_prototype_library())

    def classify(
        self,
        image_path: Path,
        *,
        knr: str | None = None,
        expected_level: str | None = None,
        exclude_source_sample: str | None = None,
    ) -> VisualClassification:
        norm_level: str | None = None
        if expected_level:
            norm_level = normalize_level(expected_level, knr=knr, allow_diverse=True)

        feats = extract_visual_features(image_path)

        # 0. Kart blir ekskludert direkte utan skjemamatching
        if norm_level == "10kart":
            return VisualClassification(
                sidetype="kart",
                ekskluder=True,
                template_id=None,
                oppslag=None,
                har_17ab=None,
                score=1.0,
                margin=1.0,
                second_best=None,
                needs_review=False,
                reason="Kart-mappe (10kart) – ikkje transkriberbart skjema",
                geometry=feats.geometry,
            )

        # 1. Blank side (ekstremt låg kontrast etter at svart skannerkant er trimma vekk)
        if feats.std_luma < 3.0:
            return VisualClassification(
                sidetype="blank",
                ekskluder=True,
                template_id=None,
                oppslag=None,
                har_17ab=None,
                score=1.0,
                margin=1.0,
                second_best=None,
                needs_review=False,
                reason=f"Blank side (std={feats.std_luma:.2f}, luma={feats.paper_luma:.0f})",
                geometry=feats.geometry,
                paper_luma=feats.paper_luma,
                paper_warmth=feats.paper_warmth,
            )

        # 2. Moderne kvitt eller kjølig blåkvitt digitalt skilleark / filmplakat / maskinskrive arkivnotat
        # Historisk 1920-papir har alltid varm gulna papirtone (p1 = +18.2, median = +27.4).
        is_modern_white = feats.paper_luma > 236.0 and feats.paper_warmth < 15.0 and feats.bottom_mean_ink < 6.0
        is_modern_cool = feats.paper_luma > 205.0 and feats.paper_warmth < 8.0 and feats.bottom_mean_ink < 8.0
        if is_modern_white or is_modern_cool:
            if feats.paper_warmth >= 6.0:
                sidetype = "arkivnotat"
            elif feats.dark_ratio > 0.04:
                sidetype = "filmplakat"
            else:
                sidetype = "skilleark"
            return VisualClassification(
                sidetype=sidetype,
                ekskluder=True,
                template_id=None,
                oppslag=None,
                har_17ab=None,
                score=0.98,
                margin=0.98,
                second_best=None,
                needs_review=False,
                reason=(
                    f"Moderne kvitt {sidetype} (papir={feats.paper_luma:.0f}, "
                    f"varme={feats.paper_warmth:.1f}, botn_blekk={feats.bottom_mean_ink:.1f})"
                ),
                geometry=feats.geometry,
                paper_luma=feats.paper_luma,
                paper_warmth=feats.paper_warmth,
            )

        # 3. Filtrer aktuelle kandidat-prototypar ut frå kjend kontekst (knr + level)
        candidates = [
            p for p in self.prototypes if p.source_sample != exclude_source_sample
        ]

        target_tid: str | None = None
        if knr and norm_level:
            if norm_level == "03_04_by_blanda":
                candidates = [p for p in candidates if p.template_id in {"03husliste_by", "04hushaldsliste_by"}]
            elif norm_level == "01_02_blanda":
                expected_area = area_type(knr)
                candidates = [
                    p
                    for p in candidates
                    if p.level in {"01hovedliste", "02kretsliste"} and p.area == expected_area
                ]
            elif norm_level == "90diverse":
                expected_area = area_type(knr)
                candidates = [p for p in candidates if p.area in {expected_area, "felles"}]
            else:
                try:
                    target_tid = resolve_template_id(knr, norm_level)
                    # For personseddel land: del prototypar mellom land og land_nord (samme layout!)
                    if target_tid in {"05personseddel_land", "05personseddel_land_nord"}:
                        candidates = [
                            p for p in candidates if p.template_id in {"05personseddel_land", "05personseddel_land_nord"}
                        ]
                    else:
                        filtered = [p for p in candidates if p.template_id == target_tid]
                        if filtered:
                            candidates = filtered
                except ValueError:
                    pass

        # 4. Berekn beste skår per unik (template_id, oppslag)-klasse
        best_per_class: dict[tuple[str, str], tuple[float, VisualPrototype]] = {}
        for proto in candidates:
            # I kontekst-modus samlar vi 05personseddel_land og _nord under target_tid
            cls_tid = target_tid if (target_tid and proto.level == norm_level) else proto.template_id
            key = (cls_tid, proto.oppslag)
            sc = similarity_score(feats, proto)
            if key not in best_per_class or sc > best_per_class[key][0]:
                best_per_class[key] = (sc, proto)

        ranked = sorted(best_per_class.items(), key=lambda kv: kv[1][0], reverse=True)
        if not ranked:
            return VisualClassification(
                sidetype="ukjent",
                ekskluder=False,
                template_id=target_tid,
                oppslag=None,
                har_17ab=None,
                score=0.0,
                margin=0.0,
                second_best=None,
                needs_review=True,
                reason="Ingen matchende prototypar",
                geometry=feats.geometry,
            )

        (best_tid, best_oppslag), (best_score, _best_proto) = ranked[0]
        if len(ranked) > 1:
            (sec_tid, sec_oppslag), (sec_score, _) = ranked[1]
            margin = best_score - sec_score
            second_best = f"{sec_tid}:{sec_oppslag}"
        else:
            margin = best_score
            second_best = None

        # 5. Moderne kvite/blå plakatar med tekst i botnhalvdelen (låg skjemalikskap + kjølig papir)
        if norm_level != "08korrespondanse" and feats.paper_luma > 205.0 and feats.paper_warmth < 8.0 and best_score < 0.05:
            sidetype = "filmplakat" if feats.dark_ratio > 0.03 else "skilleark"
            return VisualClassification(
                sidetype=sidetype,
                ekskluder=True,
                template_id=None,
                oppslag=None,
                har_17ab=None,
                score=0.95,
                margin=0.95,
                second_best=f"{best_tid}:{best_oppslag}",
                needs_review=False,
                reason=(
                    f"Moderne kvit/blå {sidetype} med låg skjemalikskap "
                    f"(skår={best_score:.2f}, papir={feats.paper_luma:.0f}, varme={feats.paper_warmth:.1f})"
                ),
                geometry=feats.geometry,
                paper_luma=feats.paper_luma,
                paper_warmth=feats.paper_warmth,
            )

        # 5b. Negativ skjemalikskap eller svært låg likskap -> arkivnotat / konvolutt / framand side
        # (Unntak for 08korrespondanse der handskrivne brev naturleg varierer mykje i layout.)
        if norm_level != "08korrespondanse" and (
            best_score < -0.05 or (best_score < 0.12 and feats.dark_ratio < 0.06)
        ):
            return VisualClassification(
                sidetype="arkivnotat",
                ekskluder=True,
                template_id=None,
                oppslag=None,
                har_17ab=None,
                score=best_score,
                margin=margin,
                second_best=f"{best_tid}:{best_oppslag}",
                needs_review=True,
                reason=f"Svært låg/negativ skjemalikskap ({best_score:.2f}) – truleg arkivnotat, konvolutt eller framand side",
                geometry=feats.geometry,
                paper_luma=feats.paper_luma,
                paper_warmth=feats.paper_warmth,
            )

        # 6. Detekter om spm 17a/17b står trykt i botnsona på personseddel side 2
        har_17ab: bool | None = None
        if best_tid.startswith("05personseddel") and best_oppslag == "side_2":
            har_17ab = feats.q17_band_mean_ink >= 8.0

        needs_review = best_score < 0.25 or (len(ranked) > 1 and margin < 0.04)
        if norm_level == "08korrespondanse" and best_tid == "08korrespondanse":
            needs_review = False
        reason = (
            f"Match {best_tid}:{best_oppslag} (skår={best_score:.3f}, margin={margin:.3f}, "
            f"papir_varme={feats.paper_warmth:.1f})"
        )
        is_korr = best_tid == "08korrespondanse"
        return VisualClassification(
            sidetype="korrespondanse" if is_korr else "skjema",
            ekskluder=is_korr and norm_level != "08korrespondanse",
            template_id=best_tid,
            oppslag=best_oppslag,
            har_17ab=har_17ab,
            score=best_score,
            margin=margin,
            second_best=second_best,
            needs_review=needs_review,
            reason=reason,
            geometry=feats.geometry,
            paper_luma=feats.paper_luma,
            paper_warmth=feats.paper_warmth,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="visual-classifier",
        description="Rask LLM-fri klassifisering av 1920-skjema med 64x64 miniatyrkorrelasjon.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-prototypes", help="Bygg visual_prototypes.json frå manifest.json.")
    p_build.add_argument("--manifest", type=Path, default=None)
    p_build.add_argument("--out", type=Path, default=None)

    p_bench = sub.add_parser("benchmark", help="Test fart og treffsikkerheit på ei mappe med JPG-bilete.")
    p_bench.add_argument("folder", type=Path, help="Mappe med JPG-bilete.")
    p_bench.add_argument("--knr", required=True)
    p_bench.add_argument("--level", required=True)
    p_bench.add_argument("--limit", type=int, default=100)
    p_bench.add_argument("--show-details", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = find_project_root()

    if args.command == "build-prototypes":
        manifest = args.manifest or (root / "data" / "schema_samples" / "manifest.json")
        out = args.out or (root / "data" / "visual_prototypes.json")
        protos = build_prototype_library(manifest)
        save_prototype_library(protos, out)
        print(f"Bygde {len(protos)} visuelle prototypar -> {out} ({out.stat().st_size // 1024} KB)")
        return 0

    if args.command == "benchmark":
        clf = FastVisualClassifier.from_default()
        files = sorted(args.folder.glob("*.jpg"))[: args.limit]
        if not files:
            print(f"Ingen .jpg-filer i {args.folder}")
            return 1
        t0 = time.monotonic()
        counts: dict[str, int] = {}
        review_count = 0
        q17_true = 0
        q17_false = 0
        for p in files:
            res = clf.classify(p, knr=args.knr, expected_level=args.level)
            key = f"{res.sidetype}:{res.oppslag or 'excl'}"
            counts[key] = counts.get(key, 0) + 1
            if res.needs_review:
                review_count += 1
            if res.har_17ab is True:
                q17_true += 1
            elif res.har_17ab is False:
                q17_false += 1
            if args.show_details:
                print(
                    f"  {p.name:<38} -> {key:<28} skår={res.score:.3f} margin={res.margin:.3f} "
                    f"17ab={res.har_17ab} review={res.needs_review}"
                )
        elapsed = time.monotonic() - t0
        rate = len(files) / max(elapsed, 1e-6)
        print(f"\nKlassifiserte {len(files)} bilete på {elapsed:.3f}s ({rate:.1f} bilete/sek, 1 CPU-kjerne)")
        print(f"Fordeling: {counts}")
        if q17_true or q17_false:
            print(f"17a/17b på side 2: ja={q17_true}, nei={q17_false}")
        print(f"Flagga for gjennomgang (needs_review): {review_count}/{len(files)}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

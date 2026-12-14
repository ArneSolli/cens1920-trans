"""Konvertering av eksterne batch4-transkripsjonar (husholdn, husliste, husoghhl) til census1920 v2.0-malar.

Les JSONL-filene frå t.d. `/scan2/cens/transcriptions/transcriptions_batch4/`:
  - `husliste_*.jsonl`  -> `03husliste_by`       (`oppslag_4_1` frå side 1+4, `oppslag_2_3` frå side 2+3)
  - `husholdn_*.jsonl`  -> `04hushaldsliste_by`  (`oppslag_4_1` frå side 1,   `oppslag_2_3` frå side 2)
  - `husoghhl_*.jsonl`  -> `04husoghushald_land` (`oppslag_4_1` frå side 1,   `oppslag_2_3` frå side 2)

Handterer automatisk:
- Samanslåing av delte oppslagssider med same `(knr, fsid)` (t.d. side 1 + side 4 -> `oppslag_4_1`,
  side 2 + side 3 -> `oppslag_2_3`, samt duplikate halvdelar som `('1','1')` eller `('4','4')`).
- Opprydding av kjende batch4-artefaktar (t.d. ekkostrengar som `hovedhusholdningen.boligopgave...`
  og trykte spørsmål framfor tal på side 3 av huslista).
- Validering mot dei faktiske JSON-malane i `templates/census1920/` via `validate_transcription_output`.
- Skriving til rein mappestruktur `<out_root>/komm/<knr>/<level>.jsonl`, sortert etter `(fsid, oppslag)`.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any

from py_scripts.census1920.taxonomy import (
    is_by,
    normalize_knr,
    resolve_template_id,
    resolve_template_path_by_id,
    uses_nord_17ab,
)
from py_scripts.census1920.templates import load_template, validate_transcription_output

DEFAULT_BATCH4_SRC = Path("/scan2/cens/transcriptions/transcriptions_batch4")
DEFAULT_ODTA_OUT = Path("/scan2/cens/odta/1920")

# (fil-prefiks, nivåkode, standard template_id – personse vel mellom _by / _land / _land_nord per knr)
SUPPORTED_DATASETS: dict[str, tuple[str, str]] = {
    "husliste": ("03husliste", "03husliste_by"),
    "husholdn": ("04hushaldsliste", "04hushaldsliste_by"),
    "husoghhl": ("04husoghushald", "04husoghushald_land"),
    "personse": ("05personseddel", "05personseddel_by"),
}

_SCHEMA_ECHO_PREFIXES = (
    "hovedhusholdningen.",
    "sammendrag.",
    "oplysningerVedkommendeBygningen.",
    "opgaveOverBeboelsesrom.",
    "stillingIHusholdningen.",
    "helseTilstand.",
    "arbeidsevne.",
    "sivilstand.",
)

_GATE_SPLIT_RE = re.compile(r"^(.*?\S)\s+(\d+[A-Za-z]?(?:\s*[-/]\s*\d+[A-Za-z]?)?)$")
_PURE_NR_RE = re.compile(r"^\d+[A-Za-z]?(?:\s*[-/]\s*\d+[A-Za-z]?)?$")
_QUESTION_PREFIX_RE = re.compile(
    r"^(?:hvor\s+mange\b[^?]*\?|herav\s+(?:kvistleiligheter|kjellerleiligheter)|kjellerleiligheter|kvistleiligheter)\s*[:\-]?\s*",
    flags=re.IGNORECASE,
)


def _clean_scalar(val: Any, *, stats: Counter[str] | None = None) -> Any:
    """Rens skalarverdiar for tomme strengar og batch4-skjemaekko."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val
    s = str(val).strip()
    if not s:
        return None
    if any(s.startswith(pref) for pref in _SCHEMA_ECHO_PREFIXES):
        if stats is not None:
            stats["schema_echo_cleaned"] += 1
        return None
    return s


def _clean_question_answer(val: Any, *, stats: Counter[str] | None = None) -> Any:
    """Fjern trykt spørsmålstekst dersom modellen kopierte han framfor svaret (t.d. husliste side 3)."""
    cleaned = _clean_scalar(val, stats=stats)
    if not isinstance(cleaned, str):
        return cleaned
    stripped = _QUESTION_PREFIX_RE.sub("", cleaned).strip()
    if stripped != cleaned and stripped:
        if stats is not None:
            stats["question_prefix_cleaned"] += 1
        return stripped
    return cleaned


def _split_gate_and_nr(raw_gate: Any, *, stats: Counter[str] | None = None) -> tuple[str | None, str | None]:
    """Del 'Storgata 12b' -> ('Storgata', '12b'), eller '6' -> (None, '6')."""
    val = _clean_scalar(raw_gate, stats=stats)
    if not isinstance(val, str):
        return None, None
    if _PURE_NR_RE.match(val):
        return None, val
    m = _GATE_SPLIT_RE.match(val)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return val, None


def _count_populated(obj: Any) -> int:
    """Tel kor mange ikkje-tomme bladfelt ein JSON-struktur inneheld."""
    if obj is None or obj == "" or obj is False:
        return 0
    if isinstance(obj, dict):
        return sum(_count_populated(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_populated(v) for v in obj)
    return 1


def _pick_best_side_record(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Vel beste post blant duplikatar av same side (flest utfylte felt, deretter høgast conf)."""
    best = recs[0]
    best_score = (-1, -1.0)
    for r in recs:
        tr = r.get("transcription")
        is_err = isinstance(tr, dict) and bool(tr.get("_parse_error"))
        pop = 0 if is_err else _count_populated(tr)
        conf = float((r.get("metadata") or {}).get("conf") or 0.0)
        score = (0 if is_err else 1, pop, conf)
        if score > (0 if best_score[0] < 0 else 1, best_score[0], best_score[1]):
            best = r
            best_score = (pop, conf)
    return best


def _merge_side_dicts(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Slå saman fleire postar frå same side (t.d. ('1','1') eller ('4','4')) utan å miste utfylte felt."""
    valid = [
        r
        for r in recs
        if isinstance(r.get("transcription"), dict) and not r["transcription"].get("_parse_error")
    ]
    if not valid:
        return {}
    # Sorter rikaste først slik at primærposten vinn, medan sekundærpost kan fylle inn manglande null-felt
    valid.sort(
        key=lambda r: (
            _count_populated(r["transcription"]),
            float((r.get("metadata") or {}).get("conf") or 0.0),
        ),
        reverse=True,
    )

    def _deep_fill(base: Any, extra: Any) -> Any:
        if base is None or base == "":
            return extra
        if isinstance(base, dict) and isinstance(extra, dict):
            merged = dict(base)
            for k, v in extra.items():
                if k not in merged or merged[k] is None or merged[k] == "":
                    merged[k] = v
                else:
                    merged[k] = _deep_fill(merged[k], v)
            return merged
        if isinstance(base, list) and isinstance(extra, list):
            return base if base else extra
        return base

    out = valid[0]["transcription"]
    for nxt in valid[1:]:
        out = _deep_fill(out, nxt["transcription"])
    return out


def _map_counts_3(obj: Any, *, stats: Counter[str] | None = None) -> dict[str, Any]:
    d = obj if isinstance(obj, dict) else {}
    return {
        "mannkjonn": _clean_scalar(d.get("mannkjonn"), stats=stats),
        "kvinnekjonn": _clean_scalar(d.get("kvinnekjonn"), stats=stats),
        "ialt": _clean_scalar(d.get("ialt"), stats=stats),
    }


def _map_rooms_3(obj: Any, *, stats: Counter[str] | None = None) -> dict[str, Any]:
    d = obj if isinstance(obj, dict) else {}
    return {
        "etasjer": _clean_scalar(d.get("iEtasjer"), stats=stats),
        "kjeller": _clean_scalar(d.get("iKjeller"), stats=stats),
        "kvist": _clean_scalar(d.get("paakvist"), stats=stats),
    }


def _join_checked_options(
    obj: Any,
    key_labels: list[tuple[str, str]],
    *,
    stats: Counter[str] | None = None,
) -> str | None:
    if not isinstance(obj, dict):
        return None
    picked: list[str] = []
    for key, label in key_labels:
        raw = _clean_scalar(obj.get(key), stats=stats)
        if raw is None or raw is False:
            continue
        if raw is True:
            picked.append(label)
        else:
            txt = str(raw).strip()
            if txt.lower() in {"nei", "no", "false", "0", "ingen", "-"}:
                continue
            picked.append(label if txt.lower() in {"ja", "yes", "true", "x", "1"} else txt)
    return ", ".join(dict.fromkeys(picked)) if picked else None


def _empty_forretningslokaler() -> dict[str, Any]:
    def _pair() -> dict[str, Any]:
        return {"med_beboelse": None, "uten_beboelse": None}

    return {
        "kontorlokaler": _pair(),
        "butikklokaler": _pair(),
        "fabrikklokaler": _pair(),
        "andre_verkstedslokaler": _pair(),
        "lagerrum": _pair(),
        "andre_lokaler_beskrivelse": None,
        "andre_lokaler": _pair(),
        "tilsammen": _pair(),
    }


def convert_husliste_group(
    oppslag: str,
    side_buckets: dict[str, list[dict[str, Any]]],
    *,
    stats: Counter[str] | None = None,
) -> dict[str, Any]:
    """Konverter `husliste` side 1+4 -> `oppslag_4_1`, eller side 2+3 -> `oppslag_2_3`."""
    if oppslag == "oppslag_4_1":
        s1 = _merge_side_dicts(side_buckets.get("1") or [])
        s4 = _merge_side_dicts(side_buckets.get("4") or [])
        gate_navn, gate_nr = _split_gate_and_nr(s1.get("gate"), stats=stats)

        ovb = s4.get("oplysningerVedkommendeBygningen")
        ovb = ovb if isinstance(ovb, dict) else {}
        bf = ovb.get("bygningsFormaal")
        bf = bf if isinstance(bf, dict) else {}

        data = {
            "side_1": {
                "husliste_nr": _clean_scalar(s1.get("huslisteNr"), stats=stats),
                "by": _clean_scalar(s1.get("by"), stats=stats),
                "tellingskrets_nr": _clean_scalar(s1.get("tellingskretsNr"), stats=stats),
                "gate_navn": gate_navn,
                "gate_nr": gate_nr,
                "eier": _clean_scalar(s1.get("gårdenEiesAv"), stats=stats),
                "eiers_adresse": _clean_scalar(s1.get("adresse"), stats=stats),
            },
            "side_4": {
                "forretningslokaler": _empty_forretningslokaler(),
                "bygningen": {
                    "plassering": _join_checked_options(
                        ovb.get("husType"),
                        [
                            ("enesteBygningPaEiendommen", "Eneste bygning på eiendommen"),
                            ("forgaard", "Forgård"),
                            ("sidebygning", "Sidebygning"),
                            ("bakgaard", "Bakgård"),
                        ],
                        stats=stats,
                    ),
                    "byggemateriale": _join_checked_options(
                        ovb.get("bygningsMateriale"),
                        [("murhus", "Murhus"), ("trehus", "trehus")],
                        stats=stats,
                    ),
                    "bygningstype": _join_checked_options(
                        bf,
                        [
                            ("kunBeboelseshus", "Kun beboelseshus"),
                            ("boelesesOgForretningsgaard", "Beboelses- og forretningsgård"),
                            ("kunForretningsgaard", "Kun forretningsgård"),
                            ("fabrikkbygning", "Fabrikkbygning"),
                        ],
                        stats=stats,
                    ),
                    "annet": _clean_scalar(bf.get("annet"), stats=stats),
                },
            },
        }
        return {
            "sidetype": "skjema",
            "ekskluder": False,
            "oppslag": "oppslag_4_1",
            "data": data,
            "merknader": None,
        }

    # oppslag_2_3 (side 2 + side 3)
    s2_recs = [
        r
        for r in (side_buckets.get("2") or [])
        if isinstance(r.get("transcription"), dict) and not r["transcription"].get("_parse_error")
    ]
    s3 = _merge_side_dicts(side_buckets.get("3") or [])

    # Samle leiligheter frå side 2 (og evt. duplikat side 2 utan å duplisere identiske rader)
    leiligheter: list[dict[str, Any]] = []
    seen_rows: set[str] = set()
    for r in s2_recs:
        raw_list = r["transcription"].get("opgaveOverBeboelsesrom")
        if not isinstance(raw_list, list):
            continue
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            lnr = _clean_scalar(item.get("leilighetNr"), stats=stats)
            bel = _clean_scalar(item.get("leilighetensBeliggenhet"), stats=stats)
            bos = _clean_scalar(item.get("antallBosattePersoner"), stats=stats)
            til = _clean_scalar(item.get("antallTilstedeværendePersonerNattTil1Desember"), stats=stats)
            if lnr is None and bel is None and bos is None and til is None:
                continue
            low_check = f"{bel or ''} {bos or ''} {til or ''}".lower()
            er_ledig = any(w in low_check for w in ("ledig", "ubebodd", "ubebod"))
            row = {
                "leilighet_nr": lnr,
                "beliggenhet": bel,
                "antall_bosatte": bos,
                "antall_tilstede": til,
                "er_ledig": er_ledig,
            }
            sig = json.dumps(row, ensure_ascii=False, sort_keys=True)
            if sig not in seen_rows:
                seen_rows.add(sig)
                leiligheter.append(row)

    sam = s3.get("sammendrag")
    sam = sam if isinstance(sam, dict) else {}
    herav = sam.get("herav")
    herav = herav if isinstance(herav, dict) else {}

    data = {
        "leiligheter": leiligheter,
        "tilsammen_bosatte": None,
        "tilsammen_tilstede": None,
        "antall_beboelsesleiligheter": _clean_question_answer(
            sam.get("antallBeboelsesleiligheter"), stats=stats
        ),
        "herav_kvistleiligheter": _clean_question_answer(herav.get("kvistleiligheter"), stats=stats),
        "herav_kjellerleiligheter": _clean_question_answer(
            herav.get("kjellerleiligheter"), stats=stats
        ),
        "antall_etasjer": _clean_question_answer(sam.get("antallEtasjer"), stats=stats),
    }
    return {
        "sidetype": "skjema",
        "ekskluder": False,
        "oppslag": "oppslag_2_3",
        "data": data,
        "merknader": None,
    }


def convert_husholdn_group(
    oppslag: str,
    side_buckets: dict[str, list[dict[str, Any]]],
    *,
    stats: Counter[str] | None = None,
) -> dict[str, Any]:
    """Konverter `husholdn` side 1 -> `oppslag_4_1`, side 2 -> `oppslag_2_3`."""
    if oppslag == "oppslag_4_1":
        s1 = _merge_side_dicts(side_buckets.get("1") or [])
        gate_navn, gate_nr = _split_gate_and_nr(s1.get("gate"), stats=stats)
        ap = s1.get("antallPersonerILeiligheten")
        ap = ap if isinstance(ap, dict) else {}

        data = {
            "side_1": {
                "husliste_nr": _clean_scalar(s1.get("huslisteNr"), stats=stats),
                "leilighet_nr": _clean_scalar(s1.get("leilighetNr"), stats=stats),
                "by": _clean_scalar(s1.get("by"), stats=stats),
                "tellingskrets_nr": _clean_scalar(s1.get("tellingskretsNr"), stats=stats),
                "gate_navn": gate_navn,
                "gate_nr": gate_nr,
                "bygningsdel": _clean_scalar(s1.get("forgaardSidebygningEllerBakgaard"), stats=stats),
                "oppgang": _clean_scalar(s1.get("hvilkenOpgang"), stats=stats),
                "etasje_kjeller_kvist": _clean_scalar(
                    s1.get("hvilkenEtasjeKjellerEllerKvist"), stats=stats
                ),
                "antall_husholdninger": _clean_scalar(
                    s1.get("antallHusholdningerILeiligheten"), stats=stats
                ),
                "samlet_bosatt": _map_counts_3(ap.get("bosattIHuset"), stats=stats),
                "samlet_tilstede": _map_counts_3(ap.get("tilstedeNattTil1Desember"), stats=stats),
            },
            "bihusholdning_2": None,
        }
        return {
            "sidetype": "skjema",
            "ekskluder": False,
            "oppslag": "oppslag_4_1",
            "data": data,
            "merknader": None,
        }

    # oppslag_2_3 (side 2 -> hovedhusholdning)
    s2 = _merge_side_dicts(side_buckets.get("2") or [])
    hh = s2.get("hovedhusholdningen")
    hh = hh if isinstance(hh, dict) else {}
    bolig = hh.get("boligopgave")
    bolig = bolig if isinstance(bolig, dict) else {}
    pers = hh.get("antallPersoner")
    pers = pers if isinstance(pers, dict) else {}

    data = {
        "hovedhusholdning": {
            "almindelige_vaerelser": _map_rooms_3(
                bolig.get("antallBeboelsesværelser"), stats=stats
            ),
            "pikevaerelser": _map_rooms_3(bolig.get("antallPikeværelser"), stats=stats),
            "sma_beboelsesrum": _map_rooms_3(bolig.get("lignendeSmaaBeboelsesrom"), stats=stats),
            "ialt_beboelsesrum": _map_rooms_3(bolig.get("ialtBeboelsesrom"), stats=stats),
            "kjokken": _clean_scalar(bolig.get("kjokken"), stats=stats),
            "bad": _clean_scalar(bolig.get("bad"), stats=stats),
            "husleie_pr_maned_kr": _clean_scalar(bolig.get("husleiePerMaanedKr"), stats=stats),
            "eier_eller_underpris": _clean_scalar(bolig.get("eierEllerSpesialleie"), stats=stats),
            "husleie_omfatter_annet": None,
            "bosatt": _map_counts_3(pers.get("bosattIHuset"), stats=stats),
            "tilstede": _map_counts_3(pers.get("tilstedeNattTil1Desember"), stats=stats),
            "personseddel_nr": _clean_scalar(hh.get("personseddelNummer"), stats=stats),
        },
        "bihusholdning_1": None,
    }
    return {
        "sidetype": "skjema",
        "ekskluder": False,
        "oppslag": "oppslag_2_3",
        "data": data,
        "merknader": None,
    }


def convert_husoghhl_group(
    knr: str,
    oppslag: str,
    side_buckets: dict[str, list[dict[str, Any]]],
    *,
    stats: Counter[str] | None = None,
) -> dict[str, Any]:
    """Konverter `husoghhl` side 1 -> `oppslag_4_1`, side 2 -> `oppslag_2_3`."""
    if oppslag == "oppslag_4_1":
        s1 = _merge_side_dicts(side_buckets.get("1") or [])
        sap = s1.get("samletAntallPersoner")
        sap = sap if isinstance(sap, dict) else {}

        data = {
            "side_1": {
                "liste_nr": _clean_scalar(s1.get("listeNr"), stats=stats),
                "herred": _clean_scalar(s1.get("herred"), stats=stats),
                "tellingskrets_nr": _clean_scalar(s1.get("tellingskretsNr"), stats=stats),
                "nummer_type": "matr_lope" if knr.startswith("20") else "gards_bruks",
                "gards_eller_matr_nr": _clean_scalar(s1.get("gaardsNr"), stats=stats),
                "bruks_eller_lope_nr": _clean_scalar(s1.get("bruksNr"), stats=stats),
                "bostedets_navn": _clean_scalar(s1.get("bostedetsNavn"), stats=stats),
                "antall_hus_med_beboelsesrum": _clean_scalar(
                    s1.get("antallHusMedBeboelsesrom"), stats=stats
                ),
                "antall_etasjer_i_hovedbygningen": _clean_scalar(
                    s1.get("antallEtasjerHovedbygning"), stats=stats
                ),
                "antall_saerskilte_husholdninger": _clean_scalar(
                    s1.get("antallSærskilteHusholdninger"), stats=stats
                ),
                "samlet_antall_beboelsesrum": _clean_scalar(
                    s1.get("samletAntallBeboelsesrom"), stats=stats
                ),
                "samlet_bosatt_pa_stedet": _clean_scalar(sap.get("bosattPaaStedet"), stats=stats),
                "samlet_tilstede_natt_til_1_des": _clean_scalar(
                    sap.get("tilstedeNattTil1Desember"), stats=stats
                ),
            },
            "side_4": {
                "husholdning_5": None,
                "tilleggsoppgave_bygninger": [],
                "bygninger_tilsammen": {
                    "antall_etasjer": None,
                    "antall_kjokkener": None,
                    "antall_beboelsesvaerelser": None,
                    "antall_personer_natt_til_1_des": None,
                },
            },
        }
        return {
            "sidetype": "skjema",
            "ekskluder": False,
            "oppslag": "oppslag_4_1",
            "data": data,
            "merknader": None,
        }

    # oppslag_2_3 (side 2 -> liste av husholdninger)
    s2_recs = [
        r
        for r in (side_buckets.get("2") or [])
        if isinstance(r.get("transcription"), dict) and not r["transcription"].get("_parse_error")
    ]
    husholdninger: list[dict[str, Any]] = []
    seen_hh: set[str] = set()
    for r in s2_recs:
        tr = r["transcription"]
        rom = tr.get("rom")
        rom = rom if isinstance(rom, dict) else {}
        sp = tr.get("sammendragPersoner")
        sp = sp if isinstance(sp, dict) else {}
        entry = {
            "husholdning_nr": _clean_scalar(tr.get("husholdningNr"), stats=stats),
            "eier_eller_leieforhold": _clean_scalar(tr.get("husholdningstype"), stats=stats),
            "antall_kjokkener": _clean_scalar(rom.get("antallKjokkener"), stats=stats),
            "almindelige_beboelsesvaerelser": _clean_scalar(
                rom.get("almindeligeBeboelsesvaerelser"), stats=stats
            ),
            "pikevaerelser_alkover": _clean_scalar(rom.get("pikevaerelserAlkover"), stats=stats),
            "sommerbeboelsesvaerelser": _clean_scalar(
                rom.get("sommerbeboelsesvaerelser"), stats=stats
            ),
            "ialt_beboelsesvaerelser": _clean_scalar(
                rom.get("ialtBeboelsesvaerelser"), stats=stats
            ),
            "bosatt": _map_counts_3(sp.get("fastBosatte"), stats=stats),
            "tilstede": _map_counts_3(sp.get("tilstedeNattTil1Desember"), stats=stats),
            "personseddel_nr": _clean_scalar(tr.get("personseddelNummer"), stats=stats),
            "margnotat": None,
        }
        if _count_populated(entry) == 0:
            continue
        sig = json.dumps(entry, ensure_ascii=False, sort_keys=True)
        if sig not in seen_hh:
            seen_hh.add(sig)
            husholdninger.append(entry)

    return {
        "sidetype": "skjema",
        "ekskluder": False,
        "oppslag": "oppslag_2_3",
        "data": {"husholdninger": husholdninger},
        "merknader": None,
    }


def _side_to_oppslag(side: str) -> str:
    if side in {"1", "4"}:
        return "oppslag_4_1"
    if side in {"2", "3"}:
        return "oppslag_2_3"
    return "oppslag_4_1"


def _to_bool_or_text(val: Any, *, stats: Counter[str] | None = None) -> Any:
    cleaned = _clean_scalar(val, stats=stats)
    if cleaned is None or isinstance(cleaned, bool):
        return cleaned
    low = str(cleaned).strip().rstrip(".").lower()
    if low in {"ja", "yes", "true"}:
        return True
    if low in {"nei", "nej", "no", "false"}:
        return False
    return cleaned


def _normalize_kjonn(val: Any, *, stats: Counter[str] | None = None) -> str | None:
    cleaned = _clean_scalar(val, stats=stats)
    if cleaned is None:
        return None
    low = str(cleaned).strip().lower()
    if low in {"m", "mann", "mannkjønn", "mannkjonn", "mandkjøn", "mandkjon", "gutt"}:
        return "M"
    if low in {"k", "kv", "kvinne", "kvinnekjønn", "kvinnekjonn", "kvindekjøn", "pige", "pike"}:
        return "K"
    return str(cleaned)


def _is_truthy_flag(val: Any, *, stats: Counter[str] | None = None) -> tuple[bool, str | None]:
    cleaned = _clean_scalar(val, stats=stats)
    if cleaned is None or cleaned is False:
        return False, None
    if cleaned is True:
        return True, None
    txt = str(cleaned).strip()
    low = txt.rstrip(".").lower()
    if low in {"false", "nei", "nej", "no", "0", "ingen", "-"}:
        return False, None
    if low in {"true", "ja", "yes", "1", "x"}:
        return True, None
    return True, txt


def _map_sivilstand(obj: Any, *, stats: Counter[str] | None = None) -> str | None:
    if not isinstance(obj, dict):
        cleaned = _clean_scalar(obj, stats=stats)
        return str(cleaned) if cleaned is not None else None
    mapping = (
        ("ugift", "ugift"),
        ("gift", "gift"),
        ("enke", "enke"),
        ("enkemann", "enkemann"),
        ("separertEtterBevilling", "separert"),
        ("lovligFraskilt", "fraskilt"),
    )
    picked: list[str] = []
    for key, canon in mapping:
        ok, _ = _is_truthy_flag(obj.get(key), stats=stats)
        if ok:
            picked.append(canon)
    if not picked:
        return None
    return picked[0] if len(picked) == 1 else ", ".join(picked)


def _map_arbeidsevne(obj: Any, *, stats: Counter[str] | None = None) -> str | None:
    if not isinstance(obj, dict):
        cleaned = _clean_scalar(obj, stats=stats)
        return str(cleaned) if cleaned is not None else None
    mapping = (
        ("arbeidsdyktig", "arbeidsdyktig"),
        ("vesentligNedsattArbeidsevne", "vesentlig_nedsatt"),
        ("heltArbeidsudyktig", "helt_arbeidsudyktig"),
    )
    for key, canon in mapping:
        ok, _ = _is_truthy_flag(obj.get(key), stats=stats)
        if ok:
            return canon
    return None


def _map_helse_tilstand(obj: Any, *, stats: Counter[str] | None = None) -> tuple[list[str], str | None]:
    if not isinstance(obj, dict):
        return [], None
    flags = (
        ("blind", "blind"),
        ("dovstum", "døvstum"),
        ("sinnssyk", "sinnssyk"),
        ("aandssvak", "åndssvak"),
        ("legemligVanfor", "legemlig vanfør"),
        ("syk", "syk"),
    )
    out: list[str] = []
    for key, default_label in flags:
        ok, txt = _is_truthy_flag(obj.get(key), stats=stats)
        if ok:
            out.append(txt if (txt and key == "syk") else (txt or default_label))
    hjemstavn = _clean_scalar(obj.get("hjemstavnskommune"), stats=stats)
    return out, (str(hjemstavn) if hjemstavn is not None else None)


def _map_stilling(obj: Any, *, stats: Counter[str] | None = None) -> str | None:
    if not isinstance(obj, dict):
        cleaned = _clean_scalar(obj, stats=stats)
        return str(cleaned) if cleaned is not None else None
    parts: list[str] = []
    for key, label in (
        ("hovedperson", "Hovedperson"),
        ("hustru", "Hustru"),
        ("sonn", "Sønn"),
        ("datter", "Datter"),
        ("tjener", "Tjener"),
        ("besokende", "Besøkende"),
    ):
        ok, txt = _is_truthy_flag(obj.get(key), stats=stats)
        if ok:
            parts.append(txt or label)

    losj = obj.get("losjerende")
    if isinstance(losj, dict):
        losj_parts: list[str] = []
        for keys, label in (
            (("medFullKost",), "losjerende med full kost"),
            (("medDelvísKost", "medDelvisKost"), "losjerende med delvis kost"),
            (("utenKost",), "losjerende uten kost"),
        ):
            for k in keys:
                if k in losj:
                    ok, txt = _is_truthy_flag(losj.get(k), stats=stats)
                    if ok:
                        losj_parts.append(
                            f"losjerende ({txt})" if (txt and "losjer" not in txt.lower()) else (txt or label)
                        )
                    break
        parts.extend(losj_parts)
    else:
        ok, txt = _is_truthy_flag(losj, stats=stats)
        if ok:
            parts.append(txt or "Losjerende")

    return ", ".join(dict.fromkeys(parts)) if parts else None


def convert_personse_record(
    knr: str,
    template_id: str,
    side: str,
    tr: dict[str, Any],
    *,
    stats: Counter[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Konverter éi batch4 `personse`-rad (side 1 eller side 2) til rett v2.0 personseddel-mal."""
    if side == "2":
        helse_list, hjemstavn = _map_helse_tilstand(tr.get("helseTilstand"), stats=stats)
        ho = tr.get("helseOpprinnelse")
        ho = ho if isinstance(ho, dict) else {}
        ho_parts: list[str] = []
        ok_medf, txt_medf = _is_truthy_flag(ho.get("medfodt"), stats=stats)
        if ok_medf:
            ho_parts.append(txt_medf or "medfødt")
        alder = _clean_scalar(ho.get("alderFremtraadte"), stats=stats)
        if alder is not None:
            ho_parts.append(str(alder))
        q10b = ", ".join(ho_parts) if ho_parts else None

        am = tr.get("amerikaOpphold")
        am = am if isinstance(am, dict) else {}

        data: dict[str, Any] = {
            "q9_forsorgers_hovederhverv": _clean_scalar(tr.get("forsorgersHovederhverv"), stats=stats),
            "q10a_helse_tilstand": helse_list,
            "q10a_hjemstavnskommune": hjemstavn,
            "q10b_medfodt_eller_alder": q10b,
            "q11_arbeidsevne": _map_arbeidsevne(tr.get("arbeidsevne"), stats=stats),
            "q12_statsborgerskap": _clean_scalar(tr.get("statsborgerskap"), stats=stats),
            "q13_amerika_reist_aar": _clean_scalar(am.get("aarReistFraNorge"), stats=stats),
            "q13_amerika_hjemkommet_aar": _clean_scalar(am.get("aarHjemkommet"), stats=stats),
            "q14_trossamfund": _clean_scalar(tr.get("trossamfund"), stats=stats),
            "q15_stilling_i_husholdningen": _map_stilling(tr.get("stillingIHusholdningen"), stats=stats),
            "q16a_fast_bosatt": _to_bool_or_text(tr.get("fastBosattIHuset"), stats=stats),
            "q16a_hvor_bosatt": _clean_scalar(tr.get("hvilkenBosatt"), stats=stats),
            "q16b_tilstede_natt_til_1_des": _to_bool_or_text(
                tr.get("tilstedeNattTil1Desember"), stats=stats
            ),
            "q16b_antagelig_oppholdssted": _clean_scalar(tr.get("antageligOpholdssted"), stats=stats),
        }
        if template_id == "05personseddel_land_nord":
            q17a = _clean_scalar(tr.get("nasjonalitet"), stats=stats)
            q17b = _clean_scalar(tr.get("dagligSprog"), stats=stats)
            data["q17_trykt_pa_skjema"] = True if (q17a is not None or q17b is not None) else None
            data["q17a_nasjonalitet"] = q17a
            data["q17b_hjemmesprak"] = q17b

        return "side_2", {
            "sidetype": "skjema",
            "ekskluder": False,
            "oppslag": "side_2",
            "data": data,
            "merknader": None,
        }

    # side 1
    fgk = tr.get("forGifteKvinner")
    fgk = fgk if isinstance(fgk, dict) else {}
    ag = tr.get("arbeidsgiver")
    ag = ag if isinstance(ag, dict) else {}

    if template_id == "05personseddel_by":
        header: dict[str, Any] = {
            "personseddel_nr": _clean_scalar(tr.get("personseddelNr"), stats=stats),
            "by": _clean_scalar(tr.get("by"), stats=stats),
            "tellingskrets_nr": _clean_scalar(tr.get("tellingskretsNr"), stats=stats),
            "husliste_nr": _clean_scalar(tr.get("huslisteNr"), stats=stats),
            "husholdningsliste_nr": _clean_scalar(tr.get("husholdningslisteNr"), stats=stats),
        }
    else:
        header = {
            "personseddel_nr": _clean_scalar(tr.get("personseddelNr"), stats=stats),
            "herred": _clean_scalar(tr.get("herred"), stats=stats),
            "tellingskrets_nr": _clean_scalar(tr.get("tellingskretsNr"), stats=stats),
            "hus_og_husholdningsliste_nr": _clean_scalar(
                tr.get("husOgHusholdningslisteNr"), stats=stats
            ),
            "nummer_type": "matr_lope" if knr.startswith("20") else "gards_bruks",
            "gards_eller_matr_nr": _clean_scalar(tr.get("gaardsNr"), stats=stats),
            "bruks_eller_lope_nr": _clean_scalar(tr.get("bruksNr"), stats=stats),
        }

    data_s1: dict[str, Any] = {
        **header,
        "q1_fullt_navn": _clean_scalar(tr.get("fulltNavn"), stats=stats),
        "q2_kjonn": _normalize_kjonn(tr.get("kjonn"), stats=stats),
        "q3_fodselsdag": _clean_scalar(tr.get("fodselsdag"), stats=stats),
        "q3_fodselsaar": _clean_scalar(tr.get("fodselsar"), stats=stats),
        "q4_fodested": _clean_scalar(tr.get("fodested"), stats=stats),
        "q5a_sivilstand": _map_sivilstand(tr.get("sivilstand"), stats=stats),
        "q5b_naar_gift": _clean_scalar(fgk.get("naarGift"), stats=stats),
        "q5b_antall_barn_totalt": _clean_scalar(fgk.get("samletAntallBarnIEkteskapet"), stats=stats),
        "q5b_antall_barn_i_live": _clean_scalar(fgk.get("heravILive"), stats=stats),
        "q6_levevei": _clean_scalar(tr.get("levevei"), stats=stats),
        "q7a_arbeidsgiver": _clean_scalar(ag.get("hvemArbeiderDuFor"), stats=stats),
        "q7b_leiet_arbeidshjelp": _to_bool_or_text(
            ag.get("anvenderLeiletArbeidshjelp"), stats=stats
        ),
        "q8_bierhverv": _clean_scalar(tr.get("bierhverv"), stats=stats),
    }
    return "side_1", {
        "sidetype": "skjema",
        "ekskluder": False,
        "oppslag": "side_1",
        "data": data_s1,
        "merknader": None,
    }


class _LRUFilePool:
    """Held maks `max_open` opne skrivehandtak samstundes for minneeffektiv strøyming til 700 kommunar."""

    def __init__(self, max_open: int = 64) -> None:
        self._max_open = max_open
        self._handles: OrderedDict[Path, Any] = OrderedDict()
        self._initialized: set[Path] = set()

    def write_line(self, path: Path, line: str) -> None:
        fh = self._handles.get(path)
        if fh is not None:
            self._handles.move_to_end(path)
            fh.write(line)
            return

        if len(self._handles) >= self._max_open:
            _old_path, old_fh = self._handles.popitem(last=False)
            old_fh.close()

        path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if path in self._initialized else "w"
        self._initialized.add(path)
        fh = path.open(mode, encoding="utf-8", buffering=1024 * 256)
        self._handles[path] = fh
        fh.write(line)

    def close_all(self) -> None:
        for fh in self._handles.values():
            fh.close()
        self._handles.clear()


def convert_personse_streaming(
    src_dir: Path,
    out_root: Path,
    *,
    knrs: list[str] | None = None,
    templates_dir: Path | None = None,
    blank_personse_side2: bool = False,
) -> dict[str, Any]:
    """Strøym alle `personse_*.jsonl` (5+ mill. linjer) med lågt minneforbruk til komm/<knr>/05personseddel.jsonl."""
    src_files = sorted(src_dir.glob("personse_*.jsonl"))
    if not src_files:
        raise FileNotFoundError(f"Fann ingen personse_*.jsonl-filer i {src_dir}")

    templates_by_id = {
        tid: load_template(resolve_template_path_by_id(tid, templates_dir=templates_dir))
        for tid in ("05personseddel_by", "05personseddel_land", "05personseddel_land_nord")
    }
    knr_filter = {normalize_knr(k) for k in knrs} if knrs else None
    komm_dir = out_root / "komm"

    t0 = time.monotonic()
    input_lines = 0
    bad_json_lines = 0
    validation_errors_total = 0
    stats: Counter[str] = Counter()
    oppslag_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    template_counts: Counter[str] = Counter()
    seen_knrs: set[str] = set()

    pool = _LRUFilePool(max_open=64)
    try:
        for f_idx, path in enumerate(src_files, start=1):
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for raw_line in fh:
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    input_lines += 1
                    try:
                        rec = json.loads(raw_line)
                    except json.JSONDecodeError:
                        bad_json_lines += 1
                        continue
                    md = rec.get("metadata") or {}
                    raw_knr = md.get("kommnr")
                    if not raw_knr:
                        continue
                    try:
                        knr = normalize_knr(str(raw_knr))
                    except ValueError:
                        continue
                    if knr_filter and knr not in knr_filter:
                        continue

                    seen_knrs.add(knr)
                    fsid = str(
                        md.get("fsid") or Path(str(md.get("filename") or "")).stem or f"line_{input_lines}"
                    )
                    side = str(md.get("side") or "1").strip()
                    tid = resolve_template_id(knr, "05personseddel")
                    tr = rec.get("transcription")
                    is_err = not isinstance(tr, dict) or bool(tr.get("_parse_error"))

                    conf = md.get("conf")
                    source_meta = {
                        "source": "transcriptions_batch4",
                        "source_prefix": "personse",
                        "job_ids": [str(md["job_id"])] if md.get("job_id") else [],
                        "sides_merged": [side],
                        "source_record_count": 1,
                        "parse_error_sides": [side] if is_err else [],
                        "conf_min": round(float(conf), 6) if conf is not None else None,
                        "conf_avg": round(float(conf), 6) if conf is not None else None,
                        "pdate": md.get("pdate"),
                        "original_filename": md.get("filename"),
                    }

                    if blank_personse_side2 and side == "2":
                        oppslag = "side_2"
                        status = "excluded"
                        transcription = None
                        consensus_data = None
                        val_errs = []
                        raw_err = None
                        source_meta["excluded_reason"] = "batch0_side2_field_shift"
                    elif is_err:
                        oppslag = "side_2" if side == "2" else "side_1"
                        status = "error"
                        transcription = None
                        consensus_data = None
                        val_errs = []
                        raw_err = (tr.get("raw", "")[:300] if isinstance(tr, dict) else str(tr)[:300])
                    else:
                        oppslag, transcription = convert_personse_record(
                            knr, tid, side, tr, stats=stats
                        )
                        val_errs = validate_transcription_output(
                            transcription, templates_by_id[tid], oppslag
                        )
                        if val_errs:
                            validation_errors_total += 1
                            status = "validation_error"
                        else:
                            status = "ok"
                        consensus_data = transcription["data"]
                        raw_err = None

                    out_rec: dict[str, Any] = {
                        "job_key": f"{knr}/05personseddel/{fsid}.jpg",
                        "fsid": fsid,
                        "knr": knr,
                        "level": "05personseddel",
                        "template_id": tid,
                        "oppslag": oppslag,
                        "status": status,
                        "transcription": transcription,
                        "consensus_data": consensus_data,
                        "validation_errors": val_errs,
                        "source_metadata": source_meta,
                    }
                    if raw_err:
                        out_rec["source_parse_errors"] = [raw_err]

                    out_path = komm_dir / knr / "05personseddel.jsonl"
                    pool.write_line(out_path, json.dumps(out_rec, ensure_ascii=False) + "\n")
                    status_counts[status] += 1
                    oppslag_counts[oppslag] += 1
                    template_counts[tid] += 1

            if f_idx % 5 == 0 or f_idx == len(src_files):
                print(
                    f"  [personse {f_idx}/{len(src_files)}] {input_lines:,} linjer, "
                    f"{len(seen_knrs)} kommunar, feil={status_counts['error']:,}, "
                    f"val_feil={validation_errors_total} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )
    finally:
        pool.close_all()

    elapsed = round(time.monotonic() - t0, 2)
    return {
        "prefix": "personse",
        "level": "05personseddel",
        "template_id": "05personseddel_{by,land,land_nord}",
        "template_counts": dict(sorted(template_counts.items())),
        "source_files": [p.name for p in src_files],
        "input_lines": input_lines,
        "bad_json_lines": bad_json_lines,
        "output_records": sum(status_counts.values()),
        "municipalities": len(seen_knrs),
        "status_counts": dict(sorted(status_counts.items())),
        "oppslag_counts": dict(sorted(oppslag_counts.items())),
        "validation_errors": validation_errors_total,
        "cleanups": dict(sorted(stats.items())),
        "elapsed_seconds": elapsed,
    }


def convert_dataset_prefix(
    src_dir: Path,
    out_root: Path,
    prefix: str,
    *,
    knrs: list[str] | None = None,
    templates_dir: Path | None = None,
    validate_sample_limit: int | None = None,
    blank_personse_side2: bool = False,
) -> dict[str, Any]:
    """Konverter alle `<prefix>_*.jsonl` frå `src_dir` til `<out_root>/komm/<knr>/<level>.jsonl`."""
    if prefix not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Ukjent datasett-prefiks '{prefix}'. Støtta: {', '.join(SUPPORTED_DATASETS)}."
        )
    if prefix == "personse":
        return convert_personse_streaming(
            src_dir,
            out_root,
            knrs=knrs,
            templates_dir=templates_dir,
            blank_personse_side2=blank_personse_side2,
        )
    level, template_id = SUPPORTED_DATASETS[prefix]
    template = load_template(resolve_template_path_by_id(template_id, templates_dir=templates_dir))
    knr_filter = {normalize_knr(k) for k in knrs} if knrs else None

    src_files = sorted(src_dir.glob(f"{prefix}_*.jsonl"))
    if not src_files:
        raise FileNotFoundError(f"Fann ingen {prefix}_*.jsonl-filer i {src_dir}")

    t0 = time.monotonic()
    # Grupper per (knr, fsid, oppslag) -> {side: [raw_rec, ...]}
    groups: dict[tuple[str, str, str], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    input_lines = 0
    bad_json_lines = 0

    for path in src_files:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw_line in fh:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                input_lines += 1
                try:
                    rec = json.loads(raw_line)
                except json.JSONDecodeError:
                    bad_json_lines += 1
                    continue
                md = rec.get("metadata") or {}
                raw_knr = md.get("kommnr")
                if not raw_knr:
                    continue
                try:
                    knr = normalize_knr(str(raw_knr))
                except ValueError:
                    continue
                if knr_filter and knr not in knr_filter:
                    continue
                fsid = str(md.get("fsid") or Path(str(md.get("filename") or "")).stem or f"line_{input_lines}")
                side = str(md.get("side") or "1").strip()
                oppslag = _side_to_oppslag(side)
                groups[(knr, fsid, oppslag)][side].append(rec)

    # Organiser per kommune for rask, sortert skriving til <out_root>/komm/<knr>/<level>.jsonl
    by_knr: dict[str, list[tuple[str, str, dict[str, list[dict[str, Any]]]]]] = defaultdict(list)
    for (knr, fsid, oppslag), side_buckets in groups.items():
        by_knr[knr].append((fsid, oppslag, side_buckets))

    stats: Counter[str] = Counter()
    oppslag_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    validation_errors_total = 0
    written_files = 0
    komm_dir = out_root / "komm"

    for knr in sorted(by_knr.keys()):
        entries = sorted(by_knr[knr], key=lambda x: (x[0], x[1]))
        out_path = komm_dir / knr / f"{level}.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with out_path.open("w", encoding="utf-8") as out_fh:
            for fsid, oppslag, side_buckets in entries:
                all_recs = [r for bucket in side_buckets.values() for r in bucket]
                valid_recs = [
                    r
                    for r in all_recs
                    if isinstance(r.get("transcription"), dict)
                    and not r["transcription"].get("_parse_error")
                ]
                err_recs = [r for r in all_recs if r not in valid_recs]

                sample_md = (valid_recs[0] if valid_recs else all_recs[0]).get("metadata") or {}
                confs = [
                    float((r.get("metadata") or {}).get("conf"))
                    for r in all_recs
                    if (r.get("metadata") or {}).get("conf") is not None
                ]
                source_meta = {
                    "source": "transcriptions_batch4",
                    "source_prefix": prefix,
                    "job_ids": sorted({str((r.get("metadata") or {}).get("job_id") or "") for r in all_recs} - {""}),
                    "sides_merged": sorted(side_buckets.keys()),
                    "source_record_count": len(all_recs),
                    "parse_error_sides": sorted(
                        {str((r.get("metadata") or {}).get("side") or "") for r in err_recs} - {""}
                    ),
                    "conf_min": round(min(confs), 6) if confs else None,
                    "conf_avg": round(sum(confs) / len(confs), 6) if confs else None,
                    "pdate": sample_md.get("pdate"),
                    "original_filename": sample_md.get("filename"),
                }

                job_key = f"{knr}/{level}/{fsid}.jpg"
                if not valid_recs:
                    status = "error"
                    transcription = None
                    consensus_data = None
                    val_errs: list[str] = []
                    raw_errors = [
                        (r.get("transcription") or {}).get("raw", "")[:300] for r in err_recs
                    ]
                else:
                    if prefix == "husliste":
                        transcription = convert_husliste_group(oppslag, side_buckets, stats=stats)
                    elif prefix == "husholdn":
                        transcription = convert_husholdn_group(oppslag, side_buckets, stats=stats)
                    else:
                        transcription = convert_husoghhl_group(
                            knr, oppslag, side_buckets, stats=stats
                        )

                    if validate_sample_limit is None or status_counts["ok"] < validate_sample_limit:
                        val_errs = validate_transcription_output(transcription, template, oppslag)
                    else:
                        val_errs = []

                    if val_errs:
                        validation_errors_total += 1
                        status = "validation_error"
                    elif err_recs:
                        status = "partial_ok"
                    else:
                        status = "ok"
                    consensus_data = transcription["data"]
                    raw_errors = (
                        [(r.get("transcription") or {}).get("raw", "")[:300] for r in err_recs]
                        if err_recs
                        else None
                    )

                out_rec: dict[str, Any] = {
                    "job_key": job_key,
                    "fsid": fsid,
                    "knr": knr,
                    "level": level,
                    "template_id": template_id,
                    "oppslag": oppslag,
                    "status": status,
                    "transcription": transcription,
                    "consensus_data": consensus_data,
                    "validation_errors": val_errs,
                    "source_metadata": source_meta,
                }
                if raw_errors:
                    out_rec["source_parse_errors"] = raw_errors

                out_fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                status_counts[status] += 1
                oppslag_counts[oppslag] += 1

        written_files += 1

    elapsed = round(time.monotonic() - t0, 2)
    return {
        "prefix": prefix,
        "level": level,
        "template_id": template_id,
        "source_files": [p.name for p in src_files],
        "input_lines": input_lines,
        "bad_json_lines": bad_json_lines,
        "output_records": sum(status_counts.values()),
        "municipalities": written_files,
        "status_counts": dict(sorted(status_counts.items())),
        "oppslag_counts": dict(sorted(oppslag_counts.items())),
        "validation_errors": validation_errors_total,
        "cleanups": dict(sorted(stats.items())),
        "elapsed_seconds": elapsed,
    }


def convert_batch4_all(
    src_dir: Path,
    out_root: Path,
    *,
    prefixes: list[str] | None = None,
    knrs: list[str] | None = None,
    templates_dir: Path | None = None,
    blank_personse_side2: bool = False,
) -> dict[str, Any]:
    """Konverter alle valde batch-datasett (standard: husliste, husholdn, husoghhl, personse) til out_root."""
    selected = prefixes or list(SUPPORTED_DATASETS.keys())
    out_root.mkdir(parents=True, exist_ok=True)
    t_total = time.monotonic()

    results: list[dict[str, Any]] = []
    for pref in selected:
        print(f"[KONVERTER] Startar {pref} frå {src_dir} -> {out_root / 'komm'} ...", flush=True)
        res = convert_dataset_prefix(
            src_dir,
            out_root,
            pref,
            knrs=knrs,
            templates_dir=templates_dir,
            blank_personse_side2=blank_personse_side2,
        )
        results.append(res)
        print(
            f"[FERDIG   ] {pref:<10} -> {res['output_records']:,} oppslag i {res['municipalities']} kommunar "
            f"(status={res['status_counts']}, val_feil={res['validation_errors']}, {res['elapsed_seconds']}s)",
            flush=True,
        )
        gc.collect()

    # Dersom tidlegare conversion_batch4_summary.json finst (t.d. når ein legg til personse etterpå),
    # slå saman per prefiks slik at totalrapporten viser alle konverterte datasett samla.
    summary_path = out_root / "conversion_batch4_summary.json"
    merged_by_pref: dict[str, dict[str, Any]] = {}
    if summary_path.is_file() and not knrs:
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            for prev_ds in prev.get("datasets") or []:
                if isinstance(prev_ds, dict) and prev_ds.get("prefix"):
                    merged_by_pref[str(prev_ds["prefix"])] = prev_ds
        except (json.JSONDecodeError, OSError):
            pass
    for r in results:
        merged_by_pref[r["prefix"]] = r

    ordered_results = [
        merged_by_pref[p] for p in SUPPORTED_DATASETS.keys() if p in merged_by_pref
    ]

    summary = {
        "source_dir": str(src_dir),
        "out_root": str(out_root),
        "total_input_lines": sum(r["input_lines"] for r in ordered_results),
        "total_output_records": sum(r["output_records"] for r in ordered_results),
        "total_validation_errors": sum(r["validation_errors"] for r in ordered_results),
        "elapsed_seconds": round(time.monotonic() - t_total, 2),
        "datasets": ordered_results,
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_root / "conversion_batch4_report.md").write_text(
        render_conversion_markdown(summary), encoding="utf-8"
    )
    return summary


def render_conversion_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Konverteringsrapport – `transcriptions_batch4` → census1920 v2.0",
        "",
        f"- Kjelde: `{summary['source_dir']}`",
        f"- Målrot: `{summary['out_root']}/komm/<knr>/<level>.jsonl`",
        f"- Totalt inn-linjer: **{summary['total_input_lines']:,}**",
        f"- Totalt ut-oppslag (samanslåtte `fsid`+`oppslag`): **{summary['total_output_records']:,}**",
        f"- Valideringsfeil mot v2.0-malar: **{summary['total_validation_errors']}**",
        f"- Total tid: **{summary['elapsed_seconds']}s**",
        "",
        "## Per skjematype",
        "",
        "| Prefiks | Template v2.0 | Kommunar | Inn-linjer | Ut-oppslag | Oppslag-fordeling | Status | Tid |",
        "|---|---|---:|---:|---:|---|---|---:|",
    ]
    for r in summary["datasets"]:
        opp_s = ", ".join(f"{k}:{v:,}" for k, v in r["oppslag_counts"].items())
        st_s = ", ".join(f"{k}:{v:,}" for k, v in r["status_counts"].items())
        lines.append(
            f"| `{r['prefix']}` | `{r['template_id']}` | {r['municipalities']} | "
            f"{r['input_lines']:,} | {r['output_records']:,} | {opp_s} | {st_s} | {r['elapsed_seconds']}s |"
        )
    return "\n".join(lines) + "\n"


def _extract_fsid_from_job(rec: dict[str, Any]) -> str:
    """Trekk ut rein `fs...`/`ft...`-ID frå job_key eller image-sti (strippar `no-a1450-`)."""
    raw = str(rec.get("fsid") or "").strip()
    if not raw:
        candidate = str(rec.get("image") or rec.get("job_key") or "").strip()
        raw = Path(candidate).stem if candidate else ""
    if raw.startswith("no-a1450-"):
        raw = raw[len("no-a1450-") :]
    return raw or "ukjent"


def _resolve_canonical_level(rec: dict[str, Any]) -> str | None:
    """Normaliser nivåkode (rut t.d. `01_02_blanda` til `01hovedliste` eller `02kretsliste` ut frå template_id)."""
    tid = str(rec.get("template_id") or "")
    for pref in ("01hovedliste", "02kretsliste", "07skipsliste", "08korrespondanse", "09sammendrag"):
        if tid.startswith(pref):
            return pref
    lvl = str(rec.get("level") or "").strip()
    if lvl in {"01hovedliste", "02kretsliste", "07skipsliste", "08korrespondanse", "09sammendrag"}:
        return lvl
    return None


def export_ensemble_to_odta(
    source_dir: Path,
    out_root: Path,
    *,
    levels: list[str] | None = None,
    knrs: list[str] | None = None,
    templates_dir: Path | None = None,
) -> dict[str, Any]:
    """Eksporter samrøyst-transkripsjonar (01hovedliste, 02kretsliste, 07skipsliste, 08korrespondanse, 09sammendrag) til `<out_root>/komm/<knr>/<level>.jsonl`."""
    target_levels = set(
        levels or ("01hovedliste", "02kretsliste", "07skipsliste", "08korrespondanse", "09sammendrag")
    )
    knr_filter = {normalize_knr(k) for k in knrs} if knrs else None

    # Finn alle consensus.jsonl-filer i source_dir (enten fylke_*/consensus.jsonl eller direkte consensus.jsonl)
    if source_dir.is_file():
        cons_files = [source_dir]
    else:
        cons_files = sorted(source_dir.glob("fylke_*/consensus.jsonl"))
        if not cons_files and (source_dir / "consensus.jsonl").is_file():
            cons_files = [source_dir / "consensus.jsonl"]
        if not cons_files and (source_dir / "all_consensus.jsonl").is_file():
            cons_files = [source_dir / "all_consensus.jsonl"]

    if not cons_files:
        raise FileNotFoundError(f"Fann ingen consensus.jsonl-filer i {source_dir}")

    t0 = time.monotonic()
    template_cache: dict[str, dict[str, Any]] = {}
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen_keys: set[tuple[str, str, str]] = set()

    input_records = 0
    skipped_other_level = 0
    validation_errors_total = 0
    status_by_level: dict[str, Counter[str]] = defaultdict(Counter)
    oppslag_by_level: dict[str, Counter[str]] = defaultdict(Counter)
    knrs_by_level: dict[str, set[str]] = defaultdict(set)

    for path in cons_files:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                input_records += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                raw_knr = rec.get("knr")
                if not raw_knr:
                    continue
                try:
                    knr = normalize_knr(str(raw_knr))
                except ValueError:
                    continue
                if knr_filter and knr not in knr_filter:
                    continue

                canon_level = _resolve_canonical_level(rec)
                if canon_level is None or canon_level not in target_levels:
                    skipped_other_level += 1
                    continue

                fsid = _extract_fsid_from_job(rec)
                oppslag = rec.get("oppslag")
                dedup_sig = (knr, canon_level, str(rec.get("job_key") or fsid))
                if dedup_sig in seen_keys:
                    continue
                seen_keys.add(dedup_sig)

                status = str(rec.get("status") or "error")
                tid = rec.get("template_id")
                cdata = rec.get("consensus_data")
                val_errs: list[str] = []

                if status == "ok" and isinstance(cdata, dict) and tid and oppslag:
                    transcription: dict[str, Any] | None = {
                        "sidetype": rec.get("sidetype") or "skjema",
                        "ekskluder": False,
                        "oppslag": oppslag,
                        "data": cdata,
                        "merknader": rec.get("merknader"),
                    }
                    if tid not in template_cache:
                        template_cache[tid] = load_template(
                            resolve_template_path_by_id(tid, templates_dir=templates_dir)
                        )
                    if oppslag in template_cache[tid]["oppslag"]:
                        val_errs = validate_transcription_output(
                            transcription, template_cache[tid], oppslag
                        )
                        if val_errs:
                            validation_errors_total += 1
                elif status == "excluded":
                    transcription = {
                        "sidetype": rec.get("sidetype") or "ukjent",
                        "ekskluder": True,
                        "oppslag": None,
                        "data": None,
                        "merknader": rec.get("merknader"),
                    }
                else:
                    transcription = None

                out_rec: dict[str, Any] = {
                    "job_key": rec.get("job_key") or f"{knr}/{canon_level}/{fsid}.jpg",
                    "fsid": fsid,
                    "knr": knr,
                    "level": canon_level,
                    "template_id": tid,
                    "oppslag": oppslag,
                    "status": status,
                    "transcription": transcription,
                    "consensus_data": cdata,
                    "validation_errors": val_errs,
                    "source_metadata": {
                        "source": "muni_ensemble",
                        "source_file": str(path),
                        "original_level": rec.get("level"),
                        "image": rec.get("image"),
                        "votes_total": rec.get("votes_total"),
                        "votes_ok": rec.get("votes_ok"),
                        "votes_used": rec.get("votes_used"),
                        "models_used": rec.get("models_used"),
                        "agreement_score": rec.get("agreement_score"),
                        "needs_review": rec.get("needs_review"),
                        "conflict_count": rec.get("conflict_count"),
                        "model_agreement": rec.get("model_agreement"),
                    },
                }
                if rec.get("conflicts"):
                    out_rec["conflicts"] = rec["conflicts"]

                buckets[(knr, canon_level)].append(out_rec)
                status_by_level[canon_level][status] += 1
                oppslag_by_level[canon_level][str(oppslag or "-")] += 1
                knrs_by_level[canon_level].add(knr)

    komm_dir = out_root / "komm"
    written_files = 0
    for (knr, canon_level), recs in sorted(buckets.items()):
        recs.sort(key=lambda r: (r["fsid"], str(r.get("oppslag") or "")))
        out_path = komm_dir / knr / f"{canon_level}.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        written_files += 1

    levels_summary = []
    for lvl in sorted(target_levels):
        cnt = sum(status_by_level[lvl].values())
        levels_summary.append(
            {
                "level": lvl,
                "municipalities": len(knrs_by_level[lvl]),
                "output_records": cnt,
                "status_counts": dict(sorted(status_by_level[lvl].items())),
                "oppslag_counts": dict(sorted(oppslag_by_level[lvl].items())),
            }
        )

    summary = {
        "source_dir": str(source_dir),
        "out_root": str(out_root),
        "consensus_files_read": len(cons_files),
        "input_records": input_records,
        "skipped_other_level": skipped_other_level,
        "total_output_records": sum(x["output_records"] for x in levels_summary),
        "files_written": written_files,
        "total_validation_errors": validation_errors_total,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "levels": levels_summary,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "export_odta_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_root / "export_odta_report.md").write_text(
        render_export_odta_markdown(summary), encoding="utf-8"
    )
    return summary


def render_export_odta_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Eksportrapport – `muni_ensemble` → `/scan2/cens/odta/1920/komm/<knr>/`",
        "",
        f"- Kjelde: `{summary['source_dir']}` ({summary['consensus_files_read']} fylkesfiler)",
        f"- Målrot: `{summary['out_root']}/komm/<knr>/<level>.jsonl`",
        f"- Totalt eksporterte sider: **{summary['total_output_records']:,}** i **{summary['files_written']}** kommunefiler",
        f"- Valideringsfeil mot v2.0-malar: **{summary['total_validation_errors']}**",
        f"- Tid brukt: **{summary['elapsed_seconds']}s**",
        "",
        "| Nivå | Kommunar | Sider | Oppslag | Status |",
        "|---|---:|---:|---|---|",
    ]
    for lv in summary["levels"]:
        opp_s = ", ".join(f"{k}:{v:,}" for k, v in lv["oppslag_counts"].items()) or "—"
        st_s = ", ".join(f"{k}:{v:,}" for k, v in lv["status_counts"].items()) or "—"
        lines.append(
            f"| `{lv['level']}` | {lv['municipalities']} | {lv['output_records']:,} | {opp_s} | {st_s} |"
        )
    return "\n".join(lines) + "\n"


def add_export_odta_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("data/batch_runs/muni_ensemble"),
        help="Kjeldemappe med fylke_*/consensus.jsonl (standard: data/batch_runs/muni_ensemble).",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_ODTA_OUT,
        help=f"Målrot for komm/<knr>/<level>.jsonl (standard: {DEFAULT_ODTA_OUT}).",
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        default=["01hovedliste", "02kretsliste", "07skipsliste", "08korrespondanse", "09sammendrag"],
        help="Nivå som skal eksporterast (standard: 01hovedliste 02kretsliste 07skipsliste 08korrespondanse 09sammendrag).",
    )
    parser.add_argument("--knr", nargs="*", default=None, help="Valfritt kommunefilter.")


def cmd_export_odta(args: argparse.Namespace) -> int:
    summary = export_ensemble_to_odta(
        args.src,
        args.out_root,
        levels=args.levels,
        knrs=args.knr,
    )
    print(render_export_odta_markdown(summary))
    return 0 if summary["total_validation_errors"] == 0 else 1


def add_convert_batch4_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--src",
        type=Path,
        default=DEFAULT_BATCH4_SRC,
        help=f"Kjeldemappe med batch4 JSONL-filer (standard: {DEFAULT_BATCH4_SRC}).",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_ODTA_OUT,
        help=f"Målrot for komm/<knr>/<level>.jsonl (standard: {DEFAULT_ODTA_OUT}).",
    )
    parser.add_argument(
        "--types",
        nargs="+",
        choices=tuple(SUPPORTED_DATASETS.keys()),
        default=list(SUPPORTED_DATASETS.keys()),
        help="Kva batch4-typar som skal konverterast (standard: husliste husholdn husoghhl).",
    )
    parser.add_argument(
        "--knr",
        nargs="*",
        default=None,
        help="Valfritt: filtrer på utvalde 4-sifra kommunenummer (t.d. --knr 0202 1555).",
    )
    parser.add_argument(
        "--blank-personse-side2",
        action="store_true",
        help="Set personse side 2 til blank/ekskludert (nyttig for batch0 pga. feltforskuving).",
    )


def cmd_convert_batch4(args: argparse.Namespace) -> int:
    summary = convert_batch4_all(
        args.src,
        args.out_root,
        prefixes=args.types,
        knrs=args.knr,
        blank_personse_side2=args.blank_personse_side2,
    )
    print("\n" + render_conversion_markdown(summary))
    return 0 if summary["total_validation_errors"] == 0 else 1

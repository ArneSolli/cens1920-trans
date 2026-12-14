"""Konvertering av fasit (`fasitg/`) til v2.0-malar og evaluering med CER/WER og feilstatistikk.

Støttar:
1. `convert-fasit`: Konverterer `fasitg/1920/<knr>/<nivå>/<sett>.json` til fysiske v2.0-oppslag
   (`data/fasit/fasit.jsonl` + `data/fasit/by_knr/<knr>/<level>.jsonl`), validert mot `templates/census1920/`.
2. `eval-fasit`: Samanliknar modellar, ensemble (`votes.jsonl` / `consensus.jsonl`) eller `sams`/`odta`-mapper
   mot fasiten og reknar ut eksakt-treff, normalisert treffrate, CER (teiknfeilrate), WER (ordfeilrate)
   og feilstatistikk per modell, skjemanivå og felt.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from py_scripts.census1920.consensus import normalize_for_vote
from py_scripts.census1920.taxonomy import is_by, normalize_knr, resolve_template_id, resolve_template_path_by_id
from py_scripts.census1920.templates import load_template, validate_transcription_output

_URN_FSID_RE = re.compile(r"no-a1450-([a-z0-9]+)", flags=re.IGNORECASE)

_LEVEL_DIR_TO_CANON: dict[str, str] = {
    "00samandrag": "09sammendrag",
    "01hoved": "01hovedliste",
    "02tellekrets": "02kretsliste",
    "03hus": "03husliste",
    "04hushold": "04hushaldsliste",
    "03hus_hushold": "04husoghushald",
    "05person": "05personseddel",
    "07skipslister": "07skipsliste",
}


def _clean(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val
    s = str(val).strip()
    return s if s else None


def _extract_fsid_from_meta(bilete_list: list[dict[str, Any]], target_sides: tuple[int, ...]) -> str | None:
    for item in bilete_list:
        if item.get("side") in target_sides:
            urn = str(item.get("kjelde_urn") or item.get("fil") or "")
            m = _URN_FSID_RE.search(urn)
            if m:
                return m.group(1)
            stem = Path(urn).stem
            if stem:
                return re.sub(r"_[1234]$", "", stem)
    return None


def _extract_fsid_from_pred(rec: dict[str, Any]) -> str | None:
    for key in ("fsid", "image", "job_key"):
        raw = str(rec.get(key) or "").strip()
        if not raw:
            continue
        m = _URN_FSID_RE.search(raw)
        if m:
            return m.group(1)
        stem = Path(raw).stem
        if stem:
            return stem
    return None


def _to_bool_or_text(val: Any) -> Any:
    c = _clean(val)
    if c is None or isinstance(c, bool):
        return c
    low = str(c).strip().rstrip(".").lower()
    if low in {"ja", "yes", "true"}:
        return True
    if low in {"nei", "nej", "no", "false"}:
        return False
    return c


def _norm_kjonn(val: Any) -> str | None:
    c = _clean(val)
    if c is None:
        return None
    low = str(c).lower()
    if low in {"m", "mann", "mannkjønn", "mannkjonn"}:
        return "M"
    if low in {"k", "kv", "kvinne", "kvinnekjønn", "kvinnekjonn"}:
        return "K"
    return str(c)


def _split_fodselsdato(val: Any) -> tuple[str | None, str | None]:
    c = _clean(val)
    if c is None:
        return None, None
    s = str(c).strip()
    m = re.match(r"^(.+?)\s+(\d{4})$", s)
    if m:
        return m.group(1).strip(), m.group(2)
    return s, None


def _convert_fasit_record(
    knr: str,
    canon_level: str,
    raw_doc: dict[str, Any],
    set_id: str,
) -> list[tuple[str, str, str, dict[str, Any]]]:
    """Konverter eitt fasitg-dokument til liste av `(fsid, template_id, oppslag, transcription_dict)`."""
    meta = raw_doc.get("fasit_meta") or {}
    bilete = meta.get("bilete") or []
    hode = raw_doc.get("hodeinfo") or {}
    tid = resolve_template_id(knr, canon_level)
    out: list[tuple[str, str, str, dict[str, Any]]] = []

    def _wrap(oppslag: str, data: dict[str, Any]) -> dict[str, Any]:
        return {
            "sidetype": "skjema",
            "ekskluder": False,
            "oppslag": oppslag,
            "data": data,
            "merknader": _clean(meta.get("merknad")),
        }

    if canon_level == "09sammendrag":
        fsid = _extract_fsid_from_meta(bilete, (1,)) or set_id
        rader = []
        for r in raw_doc.get("kretsrader") or []:
            rader.append(
                {
                    "krets": _clean(r.get("blokk_nr")),
                    "husl": _clean(r.get("krets_husl_nr")),
                    "type": _clean(r.get("rad_type")) or "detalj",
                    "ja_ja_m": _clean(r.get("bos_til_m")),
                    "ja_ja_k": _clean(r.get("bos_til_k")),
                    "ja_nei_m": _clean(r.get("bos_ikke_til_m")),
                    "ja_nei_k": _clean(r.get("bos_ikke_til_k")),
                    "nei_ja_m": _clean(r.get("til_ikke_bos_m")),
                    "nei_ja_k": _clean(r.get("til_ikke_bos_k")),
                }
            )
        krets_bunn = []
        for ks in raw_doc.get("kretssummar") or []:
            krets_bunn.append(
                {
                    "krets": _clean(ks.get("blokk_nr") or ks.get("krets")),
                    "hjemme_m": _clean(ks.get("hjemme_m")),
                    "hjemme_k": _clean(ks.get("hjemme_k")),
                    "hjemme_tils": _clean(ks.get("hjemme_tils")),
                    "tilstede_m": _clean(ks.get("tilstede_m")),
                    "tilstede_k": _clean(ks.get("tilstede_k")),
                    "tilstede_tils": _clean(ks.get("tilstede_tils")),
                    "merknad": _clean(ks.get("merknad")),
                }
            )
        data = {
            "kommune_eller_herred": _clean(hode.get("herred_navn") or hode.get("telling_by")),
            "nummer_pa_topp": _clean(hode.get("herred_nr")),
            "antall_kolonneblokker": max((int(r.get("blokk_nr") or 1) for r in (raw_doc.get("kretsrader") or [])), default=1),
            "rader": rader,
            "kretssummer_bunn": krets_bunn,
            "korreksjoner": [],
        }
        out.append((fsid, tid, "standard", _wrap("standard", data)))
        return out

    if canon_level == "01hovedliste":
        fs1 = _extract_fsid_from_meta(bilete, (1,)) or set_id
        kr_all = raw_doc.get("krets_oversikt") or []
        kr_list = [
            {
                "krets_nr": _clean(k.get("tellekrets_nr")),
                "navn_eller_grenser": _clean(k.get("kretsnavn_grense")),
                "tellerens_navn": _clean(k.get("teller_navn")),
                "fast_bosatt": _clean(k.get("folk_bosatt")),
                "tilstedevaerende": _clean(k.get("folk_tilstede")),
                "merknad": _clean(k.get("merknad")),
            }
            for k in kr_all
        ]
        ov1 = raw_doc.get("overfores_s1") or {}
        if tid == "01hovedliste_by":
            data1 = {
                "by": _clean(hode.get("telling_by")),
                "tellingskretser": kr_list,
                "overfores_fast_bosatt": _clean(ov1.get("folk_bosatt")),
                "overfores_tilstedevaerende": _clean(ov1.get("folk_tilstede")),
            }
            out.append((fs1, tid, "side_1", _wrap("side_1", data1)))

            fs2 = _extract_fsid_from_meta(bilete, (2,)) or fs1
            av = raw_doc.get("avslutning") or {}
            sogn_list = [
                {
                    "sognets_navn": _clean(s.get("sogn_navn")),
                    "tellingskretsenes_nr": ", ".join(str(x) for x in (s.get("kretser_nr") or [])) or None,
                    "fast_bosatt": _clean(s.get("folk_bosatt")),
                    "tilstedevaerende": _clean(s.get("folk_tilstede")),
                    "merknad": _clean(s.get("merknad")),
                }
                for s in (raw_doc.get("sogn_oversikt") or [])
            ]
            data2 = {
                "sogn": sogn_list,
                "oplysninger_og_anmerkninger": _clean(raw_doc.get("merknader_tekst")),
                "sted": _clean(av.get("utfylt_sted")),
                "dato": _clean(av.get("utfylt_dato")),
                "underskrift": _clean(av.get("underskrift")),
                "tittel": None,
            }
            out.append((fs2, tid, "side_2", _wrap("side_2", data2)))
        else:
            data1 = {
                "herred": _clean(hode.get("telling_herred")),
                "prestegjeld": _clean(hode.get("prestegjeld")),
                "tellingskretser": kr_list,
                "overfores_fast_bosatt": _clean(ov1.get("folk_bosatt")),
                "overfores_tilstedevaerende": _clean(ov1.get("folk_tilstede")),
            }
            out.append((fs1, tid, "side_1", _wrap("side_1", data1)))

            fs23 = _extract_fsid_from_meta(bilete, (2, 3)) or fs1
            ov2 = raw_doc.get("overfort_s2") or {}
            sumk = raw_doc.get("sum_krets") or {}
            hsum = raw_doc.get("herred_sum") or {}
            sogn_list = [
                {
                    "type": _clean(s.get("type")),
                    "sognets_navn": _clean(s.get("sogn_navn")),
                    "tellingskretsenes_nr": ", ".join(str(x) for x in (s.get("kretser_nr") or [])) or None,
                    "fast_bosatt": _clean(s.get("folk_bosatt")),
                    "tilstedevaerende": _clean(s.get("folk_tilstede")),
                    "merknad": _clean(s.get("merknad")),
                }
                for s in (raw_doc.get("sogn_oversikt") or [])
            ]
            andre = [
                {
                    "inndeling": _clean(a.get("inndeling")),
                    "navn": _clean(a.get("navn")),
                    "tellingskretsenes_nr": _clean(a.get("kretser_nr")),
                    "fast_bosatt": _clean(a.get("folk_bosatt")),
                    "tilstedevaerende": _clean(a.get("folk_tilstede")),
                }
                for a in (raw_doc.get("andre_inndeling") or [])
            ]
            data23 = {
                "overfort_fast_bosatt": _clean(ov2.get("folk_bosatt")),
                "overfort_tilstedevaerende": _clean(ov2.get("folk_tilstede")),
                "tellingskretser_forts": [],
                "sum_fast_bosatt": _clean(sumk.get("folk_bosatt")),
                "sum_tilstedevaerende": _clean(sumk.get("folk_tilstede")),
                "sogn": sogn_list,
                "herredets_samlede_fast_bosatt": _clean(hsum.get("folk_bosatt")),
                "herredets_samlede_tilstedevaerende": _clean(hsum.get("folk_tilstede")),
                "andre_inndelinger": andre,
            }
            out.append((fs23, tid, "side_2_3", _wrap("side_2_3", data23)))

            fs4 = _extract_fsid_from_meta(bilete, (4,)) or fs1
            av = raw_doc.get("avslutning") or {}
            und = av.get("underskrift")
            und_list = und if isinstance(und, list) else ([str(und)] if _clean(und) else [])
            data4 = {
                "yderligere_oplysninger_og_anmerkninger": _clean(raw_doc.get("merknader_tekst")),
                "tellingsstyret_i_herred": _clean(av.get("tellingsstyret_i")),
                "sted": _clean(av.get("utfylt_sted")),
                "dato": _clean(av.get("utfylt_dato")),
                "underskrifter": und_list,
            }
            out.append((fs4, tid, "side_4", _wrap("side_4", data4)))
        return out

    if canon_level == "02kretsliste":
        fs1 = _extract_fsid_from_meta(bilete, (1,)) or set_id
        fs23 = _extract_fsid_from_meta(bilete, (2, 3)) or fs1
        fs4 = _extract_fsid_from_meta(bilete, (4,)) or fs1
        sumu = raw_doc.get("sum_utdrag") or {}
        av = raw_doc.get("avslutning") or {}

        if tid == "02kretsliste_by":
            data1 = {
                "tellingskrets_nr": _clean(hode.get("tellekrets_nr")),
                "by": _clean(hode.get("telling_by")),
                "tellingskretsens_navn_eller_grenser": _clean(hode.get("kretsnavn")),
            }
            rader = [
                {
                    "husliste_nr": _clean(r.get("husliste_nr")),
                    "bydel_gate_eller_rode": _clean(r.get("bydel_gate")),
                    "husets_matr_nr": _clean(r.get("husets_matrnr")),
                    "bosatt_pa_stedet": _clean(r.get("pers_bosatt")),
                    "tilstede_natt_til_1_des": _clean(r.get("pers_tilstede")),
                }
                for r in (raw_doc.get("utdrag_lister") or [])
            ]
            data23 = {
                "rader": rader,
                "sum_bosatt_pa_stedet": _clean(sumu.get("pers_bosatt")),
                "sum_tilstede_natt_til_1_des": _clean(sumu.get("pers_tilstede")),
            }
            data4 = {
                "dato": _clean(av.get("avgitt_dato")),
                "avgitt_til_magistraten_i": _clean(av.get("avgitt_til")),
                "tellerens_underskrift": _clean(av.get("teller_underskr")),
            }
        else:
            data1 = {
                "tellingskrets_nr": _clean(hode.get("tellekrets_nr")),
                "herred": _clean(hode.get("telling_herred")),
                "prestegjeld": _clean(hode.get("prestegjeld")),
                "tellingskretsens_navn": _clean(hode.get("kretsnavn")),
            }
            rader = [
                {
                    "hus_og_husholdningsliste_nr": _clean(r.get("hus_hh_liste_nr") or r.get("husliste_nr")),
                    "gards_og_bruksnr": _clean(r.get("gards_bruks_nr")),
                    "bosted_eller_beboer_navn": _clean(r.get("bosted_navn")),
                    "bosatt_pa_stedet": _clean(r.get("pers_bosatt")),
                    "tilstede_natt_til_1_des": _clean(r.get("pers_tilstede")),
                }
                for r in (raw_doc.get("utdrag_lister") or [])
            ]
            data23 = {
                "eiendomsnummer_type": "matr_og_lopenr" if knr.startswith("20") else "gards_og_bruksnr",
                "rader": rader,
                "sum_bosatt_pa_stedet": _clean(sumu.get("pers_bosatt")),
                "sum_tilstede_natt_til_1_des": _clean(sumu.get("pers_tilstede")),
            }
            data4 = {
                "hussamlinger": raw_doc.get("hussamlinger") or [],
                "oer": raw_doc.get("oyer_folkemengd") or [],
                "oplysninger_og_anmerkninger": _clean(raw_doc.get("merknader_tekst")),
                "dato": _clean(av.get("avgitt_dato")),
                "avgitt_til_ordforeren_i": _clean(av.get("avgitt_til")),
                "tellerens_underskrift": _clean(av.get("teller_underskr")),
            }

        out.append((fs1, tid, "side_1", _wrap("side_1", data1)))
        out.append((fs23, tid, "side_2_3", _wrap("side_2_3", data23)))
        out.append((fs4, tid, "side_4", _wrap("side_4", data4)))
        return out

    if canon_level == "03husliste":
        fs41 = _extract_fsid_from_meta(bilete, (1, 4)) or set_id
        fs23 = _extract_fsid_from_meta(bilete, (2, 3)) or fs41
        byg = raw_doc.get("bygning_info") or {}
        fl = raw_doc.get("forretn_lokaler") or {}

        def _fl_pair(k: str) -> dict[str, Any]:
            sub = fl.get(k) or {}
            return {
                "med_beboelse": _clean(sub.get("sammen_bolig")),
                "uten_beboelse": _clean(sub.get("uten_forbind")),
            }

        pl = byg.get("bygning_plass")
        pl_str = ", ".join(str(x) for x in pl) if isinstance(pl, list) else _clean(pl)
        data41 = {
            "side_1": {
                "husliste_nr": _clean(hode.get("husliste_nr")),
                "by": _clean(hode.get("telling_by")),
                "tellingskrets_nr": _clean(hode.get("tellekrets_nr")),
                "gate_navn": _clean(hode.get("gatenavn")),
                "gate_nr": _clean(hode.get("gatenummer")),
                "eier": _clean(hode.get("gaard_eies_av")),
                "eiers_adresse": _clean(hode.get("adresse_tekst")),
            },
            "side_4": {
                "forretningslokaler": {
                    "kontorlokaler": _fl_pair("kontorlokaler"),
                    "butikklokaler": _fl_pair("butikklokaler"),
                    "fabrikklokaler": _fl_pair("fabrikklokaler"),
                    "andre_verkstedslokaler": _fl_pair("verkstedlokaler"),
                    "lagerrum": _fl_pair("lagerrom"),
                    "andre_lokaler_beskrivelse": None,
                    "andre_lokaler": {"med_beboelse": None, "uten_beboelse": None},
                    "tilsammen": _fl_pair("sum_lokaler"),
                },
                "bygningen": {
                    "plassering": pl_str,
                    "byggemateriale": _clean(byg.get("bygning_mat")),
                    "bygningstype": _clean(byg.get("bygning_bruk")),
                    "annet": _clean(byg.get("bruk_annet") or byg.get("plass_annet") or byg.get("mat_annet")),
                },
            },
        }
        sl = raw_doc.get("sum_leilighet") or {}
        data23 = {
            "leiligheter": [
                {
                    "leilighet_nr": _clean(l.get("leilighet_nr")),
                    "beliggenhet": _clean(l.get("beliggenhet")),
                    "antall_bosatte": _clean(l.get("bosatte_pers")),
                    "antall_tilstede": _clean(l.get("tilstede_pers")),
                    "er_ledig": "ledig" in str(l.get("beliggenhet") or "").lower(),
                }
                for l in (raw_doc.get("leiligheter") or [])
            ],
            "tilsammen_bosatte": _clean(sl.get("sum_bosatte")),
            "tilsammen_tilstede": _clean(sl.get("sum_tilstede")),
            "antall_beboelsesleiligheter": _clean(raw_doc.get("antal_leilighet")),
            "herav_kvistleiligheter": _clean(raw_doc.get("herav_kvist")),
            "herav_kjellerleiligheter": _clean(raw_doc.get("herav_kjeller")),
            "antall_etasjer": _clean(raw_doc.get("antal_etasjer")),
        }
        out.append((fs41, tid, "oppslag_4_1", _wrap("oppslag_4_1", data41)))
        out.append((fs23, tid, "oppslag_2_3", _wrap("oppslag_2_3", data23)))
        return out

    if canon_level == "04hushaldsliste":
        fs41 = _extract_fsid_from_meta(bilete, (1, 4)) or set_id
        fs23 = _extract_fsid_from_meta(bilete, (2, 3)) or fs41
        pl = raw_doc.get("pers_leilighet") or {}
        hh = raw_doc.get("hovedhushold") or {}
        bih = raw_doc.get("bihushold") or []

        def _rooms(r: dict[str, Any] | None, key: str) -> dict[str, Any]:
            sub = (r or {}).get(key) or {}
            return {
                "etasjer": _clean(sub.get("i_etasjer")),
                "kjeller": _clean(sub.get("i_kjeller")),
                "kvist": _clean(sub.get("paa_kvist")),
            }

        def _bih(b: dict[str, Any] | None) -> dict[str, Any] | None:
            if not b:
                return None
            bol = b.get("boligrom") or {}
            ph = b.get("pers_hushold") or {}
            ps = b.get("personsedler_nr")
            return {
                "almindelige_vaerelser": _rooms(bol, "alm_vaerelser"),
                "pikevaerelser": _rooms(bol, "pikevaerelser"),
                "sma_beboelsesrum": _rooms(bol, "alkover_osv"),
                "ialt_beboelsesrum": _rooms(bol, "ialt_boligrom"),
                "husleie_pr_maned_kr": _clean(b.get("husleie_mnd_kr")),
                "gratis_eller_underpris": _clean(b.get("eier_underpris")),
                "husleie_omfatter_annet": _clean(b.get("leie_omfatter")),
                "bosatt": {
                    "mannkjonn": _clean(ph.get("bosatt_menn")),
                    "kvinnekjonn": _clean(ph.get("bosatt_kvinner")),
                    "ialt": _clean(ph.get("bosatt_ialt")),
                },
                "tilstede": {
                    "mannkjonn": _clean(ph.get("tilstede_menn")),
                    "kvinnekjonn": _clean(ph.get("tilstede_kvinner")),
                    "ialt": _clean(ph.get("tilstede_ialt")),
                },
                "personseddel_nr": ", ".join(str(x) for x in ps) if isinstance(ps, list) else _clean(ps),
            }

        data41 = {
            "side_1": {
                "husliste_nr": _clean(hode.get("husliste_nr")),
                "leilighet_nr": _clean(hode.get("husholdliste_nr")),
                "by": _clean(hode.get("telling_by")),
                "tellingskrets_nr": _clean(hode.get("tellekrets_nr")),
                "gate_navn": _clean(hode.get("gatenavn")),
                "gate_nr": _clean(hode.get("gatenummer")),
                "bygningsdel": _clean(hode.get("bygningsdel")),
                "oppgang": _clean(hode.get("oppgang")),
                "etasje_kjeller_kvist": _clean(hode.get("etasje")),
                "antall_husholdninger": _clean(hode.get("antal_hushold")),
                "samlet_bosatt": {
                    "mannkjonn": _clean(pl.get("bosatt_menn")),
                    "kvinnekjonn": _clean(pl.get("bosatt_kvinner")),
                    "ialt": _clean(pl.get("bosatt_ialt")),
                },
                "samlet_tilstede": {
                    "mannkjonn": _clean(pl.get("tilstede_menn")),
                    "kvinnekjonn": _clean(pl.get("tilstede_kvinner")),
                    "ialt": _clean(pl.get("tilstede_ialt")),
                },
            },
            "bihusholdning_2": _bih(bih[1] if len(bih) > 1 else None),
        }

        hh_bol = hh.get("boligrom") or {}
        hh_ph = hh.get("pers_hushold") or {}
        hh_ps = hh.get("personsedler_nr")
        data23 = {
            "hovedhusholdning": {
                "almindelige_vaerelser": _rooms(hh_bol, "alm_vaerelser"),
                "pikevaerelser": _rooms(hh_bol, "pikevaerelser"),
                "sma_beboelsesrum": _rooms(hh_bol, "alkover_osv"),
                "ialt_beboelsesrum": _rooms(hh_bol, "ialt_boligrom"),
                "kjokken": _clean(hh.get("kjokken_type")),
                "bad": _clean(hh.get("bad_type")),
                "husleie_pr_maned_kr": _clean(hh.get("husleie_mnd_kr")),
                "eier_eller_underpris": _clean(hh.get("eier_underpris")),
                "husleie_omfatter_annet": _clean(hh.get("leie_omfatter")),
                "bosatt": {
                    "mannkjonn": _clean(hh_ph.get("bosatt_menn")),
                    "kvinnekjonn": _clean(hh_ph.get("bosatt_kvinner")),
                    "ialt": _clean(hh_ph.get("bosatt_ialt")),
                },
                "tilstede": {
                    "mannkjonn": _clean(hh_ph.get("tilstede_menn")),
                    "kvinnekjonn": _clean(hh_ph.get("tilstede_kvinner")),
                    "ialt": _clean(hh_ph.get("tilstede_ialt")),
                },
                "personseddel_nr": ", ".join(str(x) for x in hh_ps) if isinstance(hh_ps, list) else _clean(hh_ps),
            },
            "bihusholdning_1": _bih(bih[0] if len(bih) > 0 else None),
        }
        out.append((fs41, tid, "oppslag_4_1", _wrap("oppslag_4_1", data41)))
        out.append((fs23, tid, "oppslag_2_3", _wrap("oppslag_2_3", data23)))
        return out

    if canon_level == "04husoghushald":
        fs41 = _extract_fsid_from_meta(bilete, (1, 4)) or set_id
        fs23 = _extract_fsid_from_meta(bilete, (2, 3)) or fs41
        hhs = raw_doc.get("husholdninger") or []

        def _conv_hh(h: dict[str, Any]) -> dict[str, Any]:
            ps = h.get("personsedler_nr")
            return {
                "husholdning_nr": _clean(h.get("hushold_nr")),
                "eier_eller_leieforhold": _clean(h.get("forhold_gard") or h.get("forhold_tekst")),
                "antall_kjokkener": _clean(h.get("antal_kjokken")),
                "almindelige_beboelsesvaerelser": _clean(h.get("bovaer_aaret")),
                "pikevaerelser_alkover": _clean(h.get("pike_alkover")),
                "sommerbeboelsesvaerelser": _clean(h.get("bovaer_sommer")),
                "ialt_beboelsesvaerelser": _clean(h.get("ialt_bovaerelser")),
                "bosatt": {
                    "mannkjonn": _clean(h.get("bosatt_menn")),
                    "kvinnekjonn": _clean(h.get("bosatt_kvinner")),
                    "ialt": _clean(h.get("bosatt_ialt")),
                },
                "tilstede": {
                    "mannkjonn": _clean(h.get("tilstede_menn")),
                    "kvinnekjonn": _clean(h.get("tilstede_kvinner")),
                    "ialt": _clean(h.get("tilstede_ialt")),
                },
                "personseddel_nr": ", ".join(str(x) for x in ps) if isinstance(ps, list) else _clean(ps),
                "margnotat": None,
            }

        hh5 = _conv_hh(hhs[4]) if len(hhs) > 4 else None
        tsum = raw_doc.get("tilleggs_sum") or {}
        data41 = {
            "side_1": {
                "liste_nr": _clean(hode.get("hus_hh_liste_nr")),
                "herred": _clean(hode.get("telling_herred")),
                "tellingskrets_nr": _clean(hode.get("tellekrets_nr")),
                "nummer_type": "matr_lope" if knr.startswith("20") else "gards_bruks",
                "gards_eller_matr_nr": _clean(hode.get("gards_nr")),
                "bruks_eller_lope_nr": _clean(hode.get("bruks_nr")),
                "bostedets_navn": _clean(hode.get("bosted_navn")),
                "antall_hus_med_beboelsesrum": _clean(raw_doc.get("antal_hus")),
                "antall_etasjer_i_hovedbygningen": _clean(raw_doc.get("antal_etasjer")),
                "antall_saerskilte_husholdninger": _clean(raw_doc.get("antal_hushold")),
                "samlet_antall_beboelsesrum": _clean(raw_doc.get("antal_boligrom")),
                "samlet_bosatt_pa_stedet": _clean(raw_doc.get("pers_bosatt")),
                "samlet_tilstede_natt_til_1_des": _clean(raw_doc.get("pers_tilstede")),
            },
            "side_4": {
                "husholdning_5": hh5,
                "tilleggsoppgave_bygninger": [
                    {
                        "bygningstype": _clean(b.get("bygning_type")),
                        "antall_etasjer": _clean(b.get("antal_etasjer")),
                        "antall_kjokkener": _clean(b.get("antal_kjokken")),
                        "antall_beboelsesvaerelser": _clean(b.get("antal_bovaer")),
                        "brukes_av_husholdning_nr": _clean(b.get("brukt_av_hhnr")),
                        "antall_personer_natt_til_1_des": _clean(b.get("pers_i_bygning")),
                        "anmerkninger": _clean(b.get("bygning_merkn")),
                    }
                    for b in (raw_doc.get("bygningar") or [])
                ],
                "bygninger_tilsammen": {
                    "antall_etasjer": None,
                    "antall_kjokkener": _clean(tsum.get("sum_kjokken")),
                    "antall_beboelsesvaerelser": _clean(tsum.get("sum_bovaer")),
                    "antall_personer_natt_til_1_des": _clean(tsum.get("sum_personer")),
                },
            },
        }
        data23 = {"husholdninger": [_conv_hh(h) for h in hhs[:4]]}
        out.append((fs41, tid, "oppslag_4_1", _wrap("oppslag_4_1", data41)))
        out.append((fs23, tid, "oppslag_2_3", _wrap("oppslag_2_3", data23)))
        return out

    if canon_level == "05personseddel":
        fs1 = _extract_fsid_from_meta(bilete, (1,)) or set_id
        fs2 = _extract_fsid_from_meta(bilete, (2,)) or fs1
        sp = raw_doc.get("sporsmaal_svar") or {}
        fdag = _clean(sp.get("fodselsdag"))
        fmnd = _clean(sp.get("fodselsmaaned"))
        fodselsdag = f"{fdag} {fmnd}".strip() if (fdag is not None and fmnd is not None) else (str(fdag) if fdag is not None else fmnd)

        if tid == "05personseddel_by":
            hdr1 = {
                "personseddel_nr": _clean(hode.get("personsedl_nr")),
                "by": _clean(hode.get("telling_by")),
                "tellingskrets_nr": _clean(hode.get("tellekrets_nr")),
                "husliste_nr": _clean(hode.get("husliste_nr")),
                "husholdningsliste_nr": _clean(hode.get("husholdliste_nr")),
            }
        else:
            hdr1 = {
                "personseddel_nr": _clean(hode.get("personsedl_nr")),
                "herred": _clean(hode.get("telling_herred")),
                "tellingskrets_nr": _clean(hode.get("tellekrets_nr")),
                "hus_og_husholdningsliste_nr": _clean(hode.get("hus_hh_liste_nr")),
                "nummer_type": "matr_lope" if knr.startswith("20") else "gards_bruks",
                "gards_eller_matr_nr": _clean(hode.get("gards_nr")),
                "bruks_eller_lope_nr": _clean(hode.get("bruks_nr")),
            }
        data1 = {
            **hdr1,
            "q1_fullt_navn": _clean(sp.get("fullt_navn")),
            "q2_kjonn": _norm_kjonn(sp.get("kjonn_valg")),
            "q3_fodselsdag": fodselsdag,
            "q3_fodselsaar": _clean(sp.get("fodselsaar")),
            "q4_fodested": _clean(sp.get("fodested")),
            "q5a_sivilstand": _clean(sp.get("sivilstand")),
            "q5b_naar_gift": _clean(sp.get("gift_naar")),
            "q5b_antall_barn_totalt": _clean(sp.get("antal_barn")),
            "q5b_antall_barn_i_live": _clean(sp.get("barn_i_live")),
            "q6_levevei": _clean(sp.get("levevei_hoved")),
            "q7a_arbeidsgiver": _clean(sp.get("arbeider_for")),
            "q7b_leiet_arbeidshjelp": _to_bool_or_text(sp.get("leiet_hjelp")),
            "q8_bierhverv": _clean(sp.get("bierhverv")),
        }

        sv_type = sp.get("svekkelse_type") or []
        helse_list = [str(x) for x in sv_type if _clean(x)]
        if _clean(sp.get("svekkelse_tekst")) and str(sp.get("svekkelse_tekst")).lower() not in {"nei", "ingen"}:
            helse_list.append(str(sp["svekkelse_tekst"]).strip())

        stil = _clean(sp.get("stilling_hush"))
        losj = _clean(sp.get("losjer_kost"))
        if losj and stil and "losjer" in str(stil).lower():
            stil_str = f"{stil} ({losj})"
        else:
            stil_str = f"{stil}, {losj}" if (stil and losj) else (stil or losj)

        data2: dict[str, Any] = {
            "q9_forsorgers_hovederhverv": _clean(sp.get("forsorger_yrke")),
            "q10a_helse_tilstand": helse_list,
            "q10a_hjemstavnskommune": _clean(sp.get("hjemstavn_komm")),
            "q10b_medfodt_eller_alder": _clean(sp.get("medfodt_alder")),
            "q11_arbeidsevne": _clean(sp.get("arbeidsevne")),
            "q12_statsborgerskap": _clean(sp.get("statsborgerskap")),
            "q13_amerika_reist_aar": _clean(sp.get("amerika_reist")),
            "q13_amerika_hjemkommet_aar": _clean(sp.get("amerika_hjem")),
            "q14_trossamfund": _clean(sp.get("trossamfunn")),
            "q15_stilling_i_husholdningen": stil_str,
            "q16a_fast_bosatt": _to_bool_or_text(sp.get("fast_bosatt")),
            "q16a_hvor_bosatt": _clean(sp.get("bosted_hvis_nei")),
            "q16b_tilstede_natt_til_1_des": _to_bool_or_text(sp.get("tilstede_natt")),
            "q16b_antagelig_oppholdssted": _clean(sp.get("opphold_hvis_nei")),
        }
        if tid == "05personseddel_land_nord":
            nasj = _clean(sp.get("nasjonalitet"))
            sprog = sp.get("sprog_hjemme") or []
            sprog_val = ", ".join(str(x) for x in sprog if _clean(x)) if isinstance(sprog, list) else _clean(sprog)
            data2["q17_trykt_pa_skjema"] = True if (nasj is not None or sprog_val is not None) else None
            data2["q17a_nasjonalitet"] = nasj
            data2["q17b_hjemmesprak"] = sprog_val

        out.append((fs1, tid, "side_1", _wrap("side_1", data1)))
        out.append((fs2, tid, "side_2", _wrap("side_2", data2)))
        return out

    if canon_level == "07skipsliste":
        fs1 = _extract_fsid_from_meta(bilete, (1,)) or set_id
        fs23 = _extract_fsid_from_meta(bilete, (2, 3)) or fs1
        data1 = {
            "skibsliste_nr": _clean(hode.get("skibsliste_nr")),
            "skibets_navn": _clean(hode.get("skip_navn")),
            "hjemmehorende_i": _clean(hode.get("hjemsted")),
            "drektighet_netto_regtonn": _clean(hode.get("drektighet_rt")),
            "fort_av": _clean(hode.get("forer_navn")),
            "hvor_var_skibet_1_des_1920": _clean(hode.get("skip_plassering")),
            "utfylt_av": _clean(hode.get("utfylt_av")),
            "avlevert_dato": _clean(hode.get("avlevert_dato")),
            "avlevert_til": _clean(hode.get("avlevert_til")),
            "avlevert_sted": _clean(hode.get("avlevert_sted")),
        }
        pers_list = []
        for p in raw_doc.get("personer") or []:
            fdag, faar = _split_fodselsdato(p.get("fodselsdato"))
            pers_list.append(
                {
                    "person_nr": _clean(p.get("person_nr")),
                    "fullt_navn": _clean(p.get("fullt_navn")),
                    "ekteskapelig_stilling": _clean(p.get("sivilstand")),
                    "livsstilling": _clean(p.get("livsstilling")),
                    "fodselsdag": fdag,
                    "fodselsaar": faar,
                    "fodested": _clean(p.get("fodested")),
                    "bosted": _clean(p.get("bosted_sted")),
                    "undersattlig_forhold": _clean(p.get("undersattlig")),
                    "trossamfund": _clean(p.get("trossamfunn")),
                    "amerika_reist_aar": _clean(p.get("reist_fra_norge")),
                    "amerika_hjemkommet_aar": _clean(p.get("hjemkommet_aar")),
                }
            )
        sam = raw_doc.get("samandrag") or {}
        data23 = {
            "personer": pers_list,
            "sammendrag": {
                "sjomenn_antall": _clean(sam.get("sjomenn")),
                "andre_ombord_menn": _clean(sam.get("andre_menn")),
                "andre_ombord_kvinner": _clean(sam.get("andre_kvinner")),
                "ialt": _clean(sam.get("ialt")),
                "dessuten_bodde_i_land": _clean(sam.get("i_land")),
            },
        }
        out.append((fs1, tid, "side_1", _wrap("side_1", data1)))
        out.append((fs23, tid, "side_2_3", _wrap("side_2_3", data23)))
        return out

    raise ValueError(f"Ukjent kanonisk nivå for fasit: {canon_level}")


def convert_fasitg_to_v2(
    src_dir: Path,
    out_dir: Path,
    *,
    templates_dir: Path | None = None,
) -> dict[str, Any]:
    """Konverter alle fasit-JSON-filer i `src_dir` (`fasitg/1920/...`) til v2.0 i `out_dir` (`data/fasit`)."""
    root_1920 = src_dir / "1920" if (src_dir / "1920").is_dir() else src_dir
    json_files = sorted(p for p in root_1920.rglob("*.json") if p.parent.name in _LEVEL_DIR_TO_CANON)
    if not json_files:
        raise FileNotFoundError(f"Fann ingen fasit-JSON-filer under {root_1920}")

    template_cache: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    by_knr_level: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    val_errors_total = 0

    for path in json_files:
        lvl_dir = path.parent.name
        knr = normalize_knr(path.parent.parent.name)
        canon_level = _LEVEL_DIR_TO_CANON[lvl_dir]
        raw_doc = json.loads(path.read_text(encoding="utf-8"))
        set_id = path.stem

        converted = _convert_fasit_record(knr, canon_level, raw_doc, set_id)
        meta = raw_doc.get("fasit_meta") or {}
        usikre = set(meta.get("usikre_felt") or [])

        for fsid, tid, oppslag, transcription in converted:
            if tid not in template_cache:
                template_cache[tid] = load_template(
                    resolve_template_path_by_id(tid, templates_dir=templates_dir)
                )
            errs = validate_transcription_output(transcription, template_cache[tid], oppslag)
            if errs:
                val_errors_total += len(errs)

            rec = {
                "job_key": f"{knr}/{canon_level}/no-a1450-{fsid}.jpg",
                "fsid": fsid,
                "set_id": set_id,
                "knr": knr,
                "area": "by" if is_by(knr) else "land",
                "level": canon_level,
                "template_id": tid,
                "oppslag": oppslag,
                "status": "ok",
                "transcription": transcription,
                "consensus_data": transcription["data"],
                "usikre_felt": sorted(usikre),
                "validation_errors": errs,
                "source_file": str(path),
            }
            records.append(rec)
            by_knr_level[(knr, canon_level)].append(rec)

    out_dir.mkdir(parents=True, exist_ok=True)
    fasit_jsonl = out_dir / "fasit.jsonl"
    with fasit_jsonl.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    for (knr, lvl), recs in sorted(by_knr_level.items()):
        p = out_dir / "by_knr" / knr / f"{lvl}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")

    summary = {
        "source_dir": str(src_dir),
        "out_dir": str(out_dir),
        "fasit_sets": len(json_files),
        "fasit_pages": len(records),
        "municipalities": len({r["knr"] for r in records}),
        "validation_errors": val_errors_total,
        "by_level": dict(sorted(Counter(r["level"] for r in records).items())),
        "by_template": dict(sorted(Counter(r["template_id"] for r in records).items())),
    }
    (out_dir / "fasit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


# ---------------------------------------------------------------------------
# Evaluering: CER, WER, eksakt/normalisert treffrate og feilstatistikk
# ---------------------------------------------------------------------------

def levenshtein_distance(seq_a: list[Any] | str, seq_b: list[Any] | str) -> int:
    """Klassisk Levenshtein-editavstand for både strengar (CER) og ordlister (WER)."""
    if seq_a == seq_b:
        return 0
    la, lb = len(seq_a), len(seq_b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ai = seq_a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


def _scalar_to_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "ja" if val else "nei"
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val).strip()


def anls_score(ref_val: Any, hyp_val: Any, *, threshold: float = 0.5) -> float:
    """Berekn ANLS (Average Normalized Levenshtein Similarity) i [0.0, 1.0] for eitt felt."""
    r_s = "" if ref_val is None else str(ref_val).strip().lower()
    h_s = "" if hyp_val is None else str(hyp_val).strip().lower()
    if r_s == h_s:
        return 1.0 if r_s else 0.0
    if not r_s or not h_s:
        return 0.0
    max_len = max(len(r_s), len(h_s))
    dist = levenshtein_distance(r_s, h_s)
    nlsd = dist / max_len
    if nlsd >= threshold:
        return 0.0
    return 1.0 - nlsd


def _compare_structures(
    path: str,
    ref: Any,
    hyp: Any,
    out_items: list[dict[str, Any]],
) -> None:
    """Rekursiv felt-for-felt-samanlikning av fasit (`ref`) og transkripsjon (`hyp`)."""
    if isinstance(ref, dict):
        hyp_d = hyp if isinstance(hyp, dict) else {}
        for k, rv in ref.items():
            child_path = f"{path}.{k}" if path else k
            _compare_structures(child_path, rv, hyp_d.get(k), out_items)
        return

    if isinstance(ref, list):
        has_dicts = any(isinstance(x, dict) for x in ref) or (
            isinstance(hyp, list) and any(isinstance(x, dict) for x in hyp)
        )
        if has_dicts:
            hyp_l = hyp if isinstance(hyp, list) else []
            n = max(len(ref), len(hyp_l))
            for idx in range(n):
                r_item = ref[idx] if idx < len(ref) else {}
                h_item = hyp_l[idx] if idx < len(hyp_l) else {}
                if isinstance(r_item, dict):
                    _compare_structures(f"{path}[{idx}]", r_item, h_item, out_items)
                elif isinstance(h_item, dict):
                    _compare_structures(f"{path}[{idx}]", {k: None for k in h_item}, h_item, out_items)
            return

        # Primitiv liste (t.d. helsetilstand, korreksjoner)
        r_set = sorted(n for x in ref if (n := normalize_for_vote(x)) is not None)
        h_list = hyp if isinstance(hyp, list) else ([] if hyp is None else [hyp])
        h_set = sorted(n for x in h_list if (n := normalize_for_vote(x)) is not None)
        r_str = ", ".join(r_set)
        h_str = ", ".join(h_set)
        if not r_str and not h_str:
            return
        out_items.append(
            {
                "field_path": path or "list",
                "base_field": re.sub(r"\[\d+\]", "[]", path or "list"),
                "ref": ref,
                "hyp": hyp,
                "exact": r_str == h_str,
                "norm_match": r_str == h_str,
                "anls": anls_score(r_str, h_str),
                "has_ref": bool(r_str),
                "has_hyp": bool(h_str),
            }
        )
        return

    # Skalar-bladfelt: hopp over felt der både fasit og modell er tomme/null
    r_norm = normalize_for_vote(ref)
    h_norm = normalize_for_vote(hyp)
    if r_norm is None and h_norm is None:
        return

    r_txt = _scalar_to_text(ref)
    h_txt = _scalar_to_text(hyp)
    out_items.append(
        {
            "field_path": path or "value",
            "base_field": re.sub(r"\[\d+\]", "[]", path or "value"),
            "ref": ref,
            "hyp": hyp,
            "exact": r_txt == h_txt,
            "norm_match": r_norm == h_norm,
            "anls": 1.0 if (r_norm == h_norm and r_norm is not None) else anls_score(r_norm, h_norm),
            "has_ref": r_norm is not None,
            "has_hyp": h_norm is not None,
        }
    )


def load_fasit_records(fasit_path: Path) -> list[dict[str, Any]]:
    f = fasit_path / "fasit.jsonl" if fasit_path.is_dir() else fasit_path
    if not f.is_file():
        raise FileNotFoundError(f"Fann ikkje fasit-fil: {f}")
    return [json.loads(ln) for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _load_prediction_records(
    source_path: Path,
    fasit_fsids: set[str],
) -> list[dict[str, Any]]:
    """Last prediksjonar frå votes.jsonl, consensus.jsonl, compare-mappe eller sams/odta komm-mappe."""
    files: list[Path] = []
    if source_path.is_file():
        files = [source_path]
    elif source_path.is_dir():
        if (source_path / "votes.jsonl").is_file():
            files = [source_path / "votes.jsonl"]
        elif (source_path / "consensus.jsonl").is_file():
            files = [source_path / "consensus.jsonl"]
        elif list(source_path.glob("fylke_*/votes.jsonl")):
            files = sorted(source_path.glob("fylke_*/votes.jsonl"))
        elif list(source_path.glob("fylke_*/consensus.jsonl")):
            files = sorted(source_path.glob("fylke_*/consensus.jsonl"))
        elif (source_path / "komm").is_dir():
            files = sorted((source_path / "komm").rglob("*.jsonl"))
        elif list(source_path.glob("*/results.jsonl")):
            files = sorted(source_path.glob("*/results.jsonl"))
        else:
            files = sorted(source_path.rglob("*.jsonl"))
    else:
        raise FileNotFoundError(f"Fann ikkje kjelde: {source_path}")

    preds: list[dict[str, Any]] = []
    for p in files:
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                fsid = _extract_fsid_from_pred(rec)
                if fsid and fsid in fasit_fsids:
                    preds.append(rec)
    return preds


_CORE_PERSON_S1 = frozenset(
    {
        "personseddel_nr",
        "by",
        "herred",
        "tellingskrets_nr",
        "husliste_nr",
        "husholdningsliste_nr",
        "hus_og_husholdningsliste_nr",
        "nummer_type",
        "gards_eller_matr_nr",
        "bruks_eller_lope_nr",
        "q1_fullt_navn",
        "q2_kjonn",
        "q3_fodselsdag",
        "q3_fodselsaar",
        "q4_fodested",
        "q5a_sivilstand",
        "q6_levevei",
    }
)
_CORE_PERSON_S2 = frozenset(
    {
        "q9_forsorgers_hovederhverv",
        "q10a_helse_tilstand",
        "q10a_hjemstavnskommune",
        "q10b_medfodt_eller_alder",
        "q11_arbeidsevne",
        "q12_statsborgerskap",
        "q14_trossamfund",
        "q15_stilling_i_husholdningen",
    }
)
_CORE_HUSHOLDN_S1 = frozenset(
    {
        "side_1.husliste_nr",
        "side_1.leilighet_nr",
        "side_1.by",
        "side_1.tellingskrets_nr",
        "side_1.gate_navn",
        "side_1.gate_nr",
        "side_1.bygningsdel",
        "side_1.oppgang",
        "side_1.etasje_kjeller_kvist",
    }
)
_CORE_HUSOGHHL_S1 = frozenset(
    {
        "side_1.liste_nr",
        "side_1.herred",
        "side_1.tellingskrets_nr",
        "side_1.gards_eller_matr_nr",
        "side_1.bruks_eller_lope_nr",
        "side_1.bostedets_navn",
    }
)
_CORE_HUSOGHHL_HH1 = frozenset(
    {
        "husholdninger[].eier_eller_leieforhold",
        "husholdninger[].antall_kjokkener",
        "husholdninger[].almindelige_beboelsesvaerelser",
        "husholdninger[].pikevaerelser_alkover",
        "husholdninger[].sommerbeboelsesvaerelser",
        "husholdninger[].ialt_beboelsesvaerelser",
    }
)


def is_core_field(level: str, oppslag: str, path: str, base_field: str) -> bool:
    """Returner True dersom feltet inngår i dei definerte kjernefelta for nivået."""
    if level == "05personseddel":
        if oppslag == "side_1":
            return base_field in _CORE_PERSON_S1
        if oppslag == "side_2":
            return base_field in _CORE_PERSON_S2
        return False
    if level == "04hushaldsliste":
        if oppslag == "oppslag_4_1":
            return base_field in _CORE_HUSHOLDN_S1
        if oppslag == "oppslag_2_3":
            return base_field.startswith("hovedhusholdning.")
        return False
    if level == "03husliste":
        if oppslag == "oppslag_4_1":
            return base_field.startswith("side_1.") or base_field in {
                "side_4.bygningen.plassering",
                "side_4.bygningen.byggemateriale",
                "side_4.bygningen.bygningstype",
            }
        return False
    if level == "02kretsliste":
        if oppslag == "side_2_3":
            return base_field.startswith("rader[].")
        return False
    if level == "04husoghushald":
        if oppslag == "oppslag_4_1":
            return base_field in _CORE_HUSOGHHL_S1
        if oppslag == "oppslag_2_3":
            return path.startswith("husholdninger[0].") and base_field in _CORE_HUSOGHHL_HH1
        return False
    return True


def evaluate_against_fasit(
    source_path: Path,
    fasit_path: Path,
    *,
    out_dir: Path | None = None,
    core_fields: bool = False,
) -> dict[str, Any]:
    """Evaluer modellar/samrøyst/sams mot v2.0-fasit og berekn eksakt, normalisert, CER og WER."""
    t0 = time.monotonic()
    fasit_recs = load_fasit_records(fasit_path)
    fasit_by_key: dict[tuple[str, str], dict[str, Any]] = {
        (r["fsid"], r["oppslag"]): r for r in fasit_recs
    }
    fasit_by_fsid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in fasit_recs:
        fasit_by_fsid[r["fsid"]].append(r)

    preds = _load_prediction_records(source_path, set(fasit_by_fsid.keys()))

    by_model: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "pages": 0,
            "fields": 0,
            "exact": 0,
            "norm_match": 0,
            "anls_sum": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
    )
    by_level: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "pages": 0,
            "fields": 0,
            "exact": 0,
            "norm_match": 0,
            "anls_sum": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
    )
    by_field: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "count": 0,
            "exact": 0,
            "norm_match": 0,
            "anls_sum": 0.0,
            "examples": [],
        }
    )
    error_rows: list[dict[str, Any]] = []
    matched_pages = 0

    for pred in preds:
        if pred.get("status") not in {"ok", "partial_ok"}:
            continue
        fsid = _extract_fsid_from_pred(pred)
        if not fsid:
            continue
        opp = str(pred.get("oppslag") or "")
        frec = fasit_by_key.get((fsid, opp))
        if frec is None and len(fasit_by_fsid.get(fsid, [])) == 1:
            frec = fasit_by_fsid[fsid][0]
        if frec is None:
            continue

        hyp_data = pred.get("consensus_data")
        if not isinstance(hyp_data, dict):
            tr = pred.get("transcription")
            hyp_data = tr.get("data") if isinstance(tr, dict) else None
        if not isinstance(hyp_data, dict):
            continue

        model_label = str(
            pred.get("target_label")
            or (
                f"{pred.get('provider')}:{pred.get('model')}"
                if pred.get("provider")
                else (pred.get("source_metadata") or {}).get("source") or "consensus"
            )
        )

        items: list[dict[str, Any]] = []
        _compare_structures("", frec["consensus_data"], hyp_data, items)
        if core_fields:
            items = [
                it
                for it in items
                if is_core_field(frec["level"], frec["oppslag"], it["field_path"], it["base_field"])
            ]
            if not items:
                continue

        matched_pages += 1

        m_agg = by_model[model_label]
        l_agg = by_level[frec["level"]]
        m_agg["pages"] += 1
        l_agg["pages"] += 1

        for it in items:
            is_tp = bool(it["norm_match"] and it["has_ref"])
            is_fp = bool(it["has_hyp"] and not it["norm_match"])
            is_fn = bool(it["has_ref"] and not it["norm_match"])
            for agg in (m_agg, l_agg):
                agg["fields"] += 1
                agg["exact"] += 1 if it["exact"] else 0
                agg["norm_match"] += 1 if it["norm_match"] else 0
                agg["anls_sum"] += it["anls"]
                agg["tp"] += 1 if is_tp else 0
                agg["fp"] += 1 if is_fp else 0
                agg["fn"] += 1 if is_fn else 0

            fk = (frec["level"], it["base_field"])
            fa = by_field[fk]
            fa["count"] += 1
            fa["exact"] += 1 if it["exact"] else 0
            fa["norm_match"] += 1 if it["norm_match"] else 0
            fa["anls_sum"] += it["anls"]

            if not it["norm_match"]:
                err_detail = {
                    "model": model_label,
                    "knr": frec["knr"],
                    "level": frec["level"],
                    "fsid": fsid,
                    "oppslag": frec["oppslag"],
                    "field_path": it["field_path"],
                    "fasit": it["ref"],
                    "pred": it["hyp"],
                    "anls": round(it["anls"], 4),
                }
                error_rows.append(err_detail)
                if len(fa["examples"]) < 3:
                    fa["examples"].append(
                        {"fsid": fsid, "model": model_label, "fasit": it["ref"], "pred": it["hyp"]}
                    )

    def _finalize(d: dict[str, Any]) -> dict[str, Any]:
        f = max(1, d["fields"])
        tp, fp, fn = d["tp"], d["fp"], d["fn"]
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        return {
            "pages": d["pages"],
            "fields": d["fields"],
            "exact_rate": round(d["exact"] / f, 4),
            "norm_rate": round(d["norm_match"] / f, 4),
            "anls": round(d["anls_sum"] / f, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    model_rows = [
        {"model": m, **_finalize(agg)}
        for m, agg in sorted(by_model.items(), key=lambda kv: -(kv[1]["anls_sum"] / max(1, kv[1]["fields"])))
    ]
    level_rows = [
        {"level": lv, **_finalize(agg)} for lv, agg in sorted(by_level.items())
    ]

    hardest_fields = sorted(
        [
            {
                "level": lv,
                "field": fld,
                "count": fa["count"],
                "norm_rate": round(fa["norm_match"] / max(1, fa["count"]), 4),
                "anls": round(fa["anls_sum"] / max(1, fa["count"]), 4),
                "examples": fa["examples"],
            }
            for (lv, fld), fa in by_field.items()
            if fa["count"] >= 2 and fa["norm_match"] < fa["count"]
        ],
        key=lambda x: (x["anls"], -x["count"]),
    )[:20]

    summary = {
        "source": str(source_path),
        "fasit": str(fasit_path),
        "core_fields": core_fields,
        "fasit_pages_total": len(fasit_recs),
        "matched_evaluations": matched_pages,
        "unique_fasit_pages_matched": len({(r["fsid"], r["oppslag"]) for r in fasit_recs if any(_extract_fsid_from_pred(p) == r["fsid"] for p in preds)}),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "models": model_rows,
        "levels": level_rows,
        "hardest_fields": hardest_fields,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "fasit_eval_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "fasit_eval_report.md").write_text(
            render_fasit_eval_markdown(summary), encoding="utf-8"
        )
        with (out_dir / "fasit_eval_errors.jsonl").open("w", encoding="utf-8") as fh:
            for e in error_rows:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")

    return summary


def render_fasit_eval_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Fasit-evaluering og feilstatistikk – Folketellinga 1920",
        "",
        f"- Kjelde: `{summary['source']}`",
        f"- Fasit: `{summary['fasit']}` ({summary['fasit_pages_total']} fysiske sider)",
        f"- Modus: **{'Kjernefelt (--core-fields)' if summary.get('core_fields') else 'Alle felt'}**",
        f"- Treff mot fasit: **{summary['unique_fasit_pages_matched']}** unike sider (**{summary['matched_evaluations']}** side-evalueringar)",
        "",
        "## Per modell / kjelde",
        "",
        "| Modell / kjelde | Sider | Felt | Eksakt treff | Normalisert treff | ANLS | Presisjon | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in summary["models"]:
        lines.append(
            f"| `{m['model']}` | {m['pages']} | {m['fields']} | "
            f"{m['exact_rate'] * 100:.1f}% | **{m['norm_rate'] * 100:.1f}%** | "
            f"**{m['anls'] * 100:.1f}%** | {m['precision'] * 100:.1f}% | "
            f"{m['recall'] * 100:.1f}% | **{m['f1'] * 100:.1f}%** |"
        )

    lines.extend(
        [
            "",
            "## Per skjemanivå",
            "",
            "| Nivå | Evalueringar | Felt | Eksakt treff | Normalisert treff | ANLS | Presisjon | Recall | F1 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for lv in summary["levels"]:
        lines.append(
            f"| `{lv['level']}` | {lv['pages']} | {lv['fields']} | "
            f"{lv['exact_rate'] * 100:.1f}% | **{lv['norm_rate'] * 100:.1f}%** | "
            f"**{lv['anls'] * 100:.1f}%** | {lv['precision'] * 100:.1f}% | "
            f"{lv['recall'] * 100:.1f}% | **{lv['f1'] * 100:.1f}%** |"
        )

    if summary["hardest_fields"]:
        lines.extend(
            [
                "",
                "## Felt med flest avvik (topp 15)",
                "",
                "| Nivå | Felt | Antal | Normalisert treff | ANLS | Døme (fasit vs pred) |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for hf in summary["hardest_fields"][:15]:
            ex = hf["examples"][0] if hf["examples"] else {}
            ex_s = f"`{ex.get('fasit')!r}` vs `{ex.get('pred')!r}`" if ex else "—"
            lines.append(
                f"| `{hf['level']}` | `{hf['field']}` | {hf['count']} | "
                f"{hf['norm_rate'] * 100:.1f}% | {hf['anls'] * 100:.1f}% | {ex_s} |"
            )

    return "\n".join(lines) + "\n"


def add_convert_fasit_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--src", type=Path, default=Path("fasitg"), help="Kjelde-mappe (standard: fasitg).")
    parser.add_argument("--out-dir", type=Path, default=Path("data/fasit"), help="Målmappe (standard: data/fasit).")


def cmd_convert_fasit(args: argparse.Namespace) -> int:
    s = convert_fasitg_to_v2(args.src, args.out_dir)
    print(
        f"Konverterte {s['fasit_sets']} fasit-sett -> {s['fasit_pages']} fysiske sider "
        f"({s['municipalities']} kommunar, valideringsfeil={s['validation_errors']}) -> {args.out_dir}"
    )
    return 0 if s["validation_errors"] == 0 else 1


def add_eval_fasit_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "source",
        type=Path,
        help="Kjelde: votes.jsonl, consensus.jsonl, compare-mappe, sams/ eller odta/1920/komm.",
    )
    parser.add_argument("--fasit", type=Path, default=Path("data/fasit"), help="Fasit-mappe/fil (standard: data/fasit).")
    parser.add_argument("--out-dir", type=Path, default=None, help="Målmappe for rapport og feilstatistikk.")
    parser.add_argument("--core-fields", action="store_true", help="Evaluer berre dei definerte kjernefelta per skjemanivå.")


def cmd_eval_fasit(args: argparse.Namespace) -> int:
    out_dir = args.out_dir or (args.source if args.source.is_dir() else args.source.parent) / "fasit_eval"
    summary = evaluate_against_fasit(args.source, args.fasit, out_dir=out_dir, core_fields=args.core_fields)
    print("\n" + render_fasit_eval_markdown(summary))
    print(f"Rapport lagra til {out_dir / 'fasit_eval_report.md'} og {out_dir / 'fasit_eval_errors.jsonl'}")
    return 0

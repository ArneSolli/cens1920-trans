"""Einingstestar for konvertering av batch4-transkripsjonar til census1920 v2.0-malar."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from py_scripts.census1920.convert_batch4 import (
    convert_batch4_all,
    export_ensemble_to_odta,
)
from py_scripts.census1920.merge_batches import merge_batches_to_sams


class TestConvertBatch4(unittest.TestCase):
    def test_converts_and_validates_husliste_husholdn_and_husoghhl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "batch4"
            out_root = Path(tmp) / "odta" / "1920"
            src_dir.mkdir(parents=True)

            # 1. husliste: side 1 + side 4 (same fsid -> oppslag_4_1) og side 2 + side 3 (-> oppslag_2_3)
            husliste_rows = [
                {
                    "transcription": {
                        "huslisteNr": "7",
                        "by": "Halden",
                        "tellingskretsNr": "1",
                        "gate": "Storgata 12b",
                        "gårdenEiesAv": "Nils Ringdahl",
                        "adresse": "Storgata 12b",
                    },
                    "metadata": {"kommnr": "0101", "fsid": "fs1001", "side": "1", "conf": 0.99, "job_id": "1"},
                },
                {
                    "transcription": {
                        "oplysningerVedkommendeBygningen": {
                            "husType": {"enesteBygningPaEiendommen": None, "forgaard": "Forgård", "sidebygning": None, "bakgaard": None},
                            "bygningsMateriale": {"murhus": None, "trehus": "trehus"},
                            "bygningsFormaal": {
                                "kunBeboelseshus": None,
                                "boelesesOgForretningsgaard": "Beboelses- og forretningsgård",
                                "kunForretningsgaard": None,
                                "fabrikkbygning": None,
                                "annet": "Bakeri i sidebygning",
                            },
                        }
                    },
                    "metadata": {"kommnr": "0101", "fsid": "fs1001", "side": "4", "conf": 1.0, "job_id": "1"},
                },
                {
                    "transcription": {
                        "opgaveOverBeboelsesrom": [
                            {
                                "leilighetNr": "1",
                                "leilighetensBeliggenhet": "1 etg",
                                "antallBosattePersoner": "6",
                                "antallTilstedeværendePersonerNattTil1Desember": "6",
                            },
                            {
                                "leilighetNr": "2",
                                "leilighetensBeliggenhet": "2 etg ledig",
                                "antallBosattePersoner": "0",
                                "antallTilstedeværendePersonerNattTil1Desember": "0",
                            },
                        ]
                    },
                    "metadata": {"kommnr": "0101", "fsid": "fs1002", "side": "2", "conf": 0.98, "job_id": "1"},
                },
                {
                    "transcription": {
                        "sammendrag": {
                            "antallBeboelsesleiligheter": "hvor mange beboelsesleiligheter er der i huset? 4",
                            "herav": {"kvistleiligheter": "herav kvistleiligheter 1", "kjellerleiligheter": "0"},
                            "antallEtasjer": "Hvor mange etasjer har huset (bebodd kjeller)? 2",
                        }
                    },
                    "metadata": {"kommnr": "0101", "fsid": "fs1002", "side": "3", "conf": 0.97, "job_id": "1"},
                },
                # Parse error på begge halvdelane -> status='error'
                {
                    "transcription": {"_parse_error": True, "raw": "{bad"},
                    "metadata": {"kommnr": "0101", "fsid": "fs1003", "side": "3", "conf": 0.5, "job_id": "1"},
                },
            ]
            (src_dir / "husliste_000_test.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in husliste_rows) + "\n",
                encoding="utf-8",
            )

            # 2. husholdn: duplikat side 1 ('1','1') + side 2 med skjemaekko som skal rensast
            husholdn_rows = [
                {
                    "transcription": {"huslisteNr": None, "by": None, "tellingskretsNr": "1"},
                    "metadata": {"kommnr": "0101", "fsid": "fs2001", "side": "1", "conf": 0.8, "job_id": "2"},
                },
                {
                    "transcription": {
                        "huslisteNr": "92",
                        "leilighetNr": "1",
                        "by": "Halden",
                        "tellingskretsNr": "1",
                        "gate": "Adelgata 6",
                        "forgaardSidebygningEllerBakgaard": "Forgaard",
                        "hvilkenOpgang": "1",
                        "hvilkenEtasjeKjellerEllerKvist": "1 etg",
                        "antallHusholdningerILeiligheten": "1",
                        "antallPersonerILeiligheten": {
                            "bosattIHuset": {"mannkjonn": "1", "kvinnekjonn": "2", "ialt": "3"},
                            "tilstedeNattTil1Desember": {"mannkjonn": "1", "kvinnekjonn": "2", "ialt": "3"},
                        },
                    },
                    "metadata": {"kommnr": "0101", "fsid": "fs2001", "side": "1", "conf": 1.0, "job_id": "2"},
                },
                {
                    "transcription": {
                        "hovedhusholdningen": {
                            "boligopgave": {
                                "antallBeboelsesværelser": {
                                    "iEtasjer": "2",
                                    "iKjeller": None,
                                    "paakvist": "hovedhusholdningen.boligopgave.antallPikeværelser.iEtasjer",
                                },
                                "antallPikeværelser": {"iEtasjer": None, "iKjeller": None, "paakvist": None},
                                "lignendeSmaaBeboelsesrom": {"iEtasjer": None, "iKjeller": None, "paakvist": None},
                                "ialtBeboelsesrom": {"iEtasjer": "2", "iKjeller": None, "paakvist": None},
                                "kjokken": "Eget",
                                "bad": "Intet",
                                "husleiePerMaanedKr": "25",
                                "eierEllerSpesialleie": None,
                            },
                            "antallPersoner": {
                                "bosattIHuset": {"mannkjonn": "1", "kvinnekjonn": "2", "ialt": "3"},
                                "tilstedeNattTil1Desember": {"mannkjonn": "1", "kvinnekjonn": "2", "ialt": "3"},
                            },
                            "personseddelNummer": "1-3",
                        }
                    },
                    "metadata": {"kommnr": "0101", "fsid": "fs2002", "side": "2", "conf": 1.0, "job_id": "2"},
                },
            ]
            (src_dir / "husholdn_000_test.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in husholdn_rows) + "\n",
                encoding="utf-8",
            )

            # 3. husoghhl: Finnmark (2012 -> matr_lope) + 2 hushald på side 2
            husoghhl_rows = [
                {
                    "transcription": {
                        "listeNr": "30",
                        "herred": "Alta",
                        "tellingskretsNr": "1",
                        "bostedetsNavn": "Elvebakken",
                        "gaardsNr": "3",
                        "bruksNr": "1",
                        "antallHusMedBeboelsesrom": "1",
                        "antallEtasjerHovedbygning": "1",
                        "antallSærskilteHusholdninger": "2",
                        "samletAntallBeboelsesrom": "4",
                        "samletAntallPersoner": {"bosattPaaStedet": "7", "tilstedeNattTil1Desember": "7"},
                    },
                    "metadata": {"kommnr": "2012", "fsid": "fs3001", "side": "1", "conf": 0.99, "job_id": "3"},
                },
                {
                    "transcription": {
                        "husholdningNr": "1",
                        "husholdningstype": "Eier gården",
                        "rom": {
                            "antallKjokkener": "1",
                            "almindeligeBeboelsesvaerelser": "3",
                            "pikevaerelserAlkover": None,
                            "sommerbeboelsesvaerelser": None,
                            "ialtBeboelsesvaerelser": "3",
                        },
                        "sammendragPersoner": {
                            "fastBosatte": {"mannkjonn": "2", "kvinnekjonn": "3", "ialt": "5"},
                            "tilstedeNattTil1Desember": {"mannkjonn": "2", "kvinnekjonn": "3", "ialt": "5"},
                        },
                        "personseddelNummer": "1-5",
                    },
                    "metadata": {"kommnr": "2012", "fsid": "fs3002", "side": "2", "conf": 0.99, "job_id": "3"},
                },
                {
                    "transcription": {
                        "husholdningNr": "2",
                        "husholdningstype": "Leieboer",
                        "rom": {"antallKjokkener": "1", "ialtBeboelsesvaerelser": "1"},
                        "sammendragPersoner": {
                            "fastBosatte": {"mannkjonn": "1", "kvinnekjonn": "1", "ialt": "2"},
                            "tilstedeNattTil1Desember": {"mannkjonn": "1", "kvinnekjonn": "1", "ialt": "2"},
                        },
                        "personseddelNummer": "6-7",
                    },
                    "metadata": {"kommnr": "2012", "fsid": "fs3002", "side": "2", "conf": 0.98, "job_id": "3"},
                },
            ]
            (src_dir / "husoghhl_000_test.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in husoghhl_rows) + "\n",
                encoding="utf-8",
            )

            summary = convert_batch4_all(
                src_dir,
                out_root,
                prefixes=["husliste", "husholdn", "husoghhl"],
            )
            self.assertEqual(summary["total_validation_errors"], 0)
            self.assertTrue((out_root / "conversion_batch4_summary.json").is_file())
            self.assertTrue((out_root / "conversion_batch4_report.md").is_file())

            # Verifiser husliste
            hl_lines = [
                json.loads(l)
                for l in (out_root / "komm" / "0101" / "03husliste.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(hl_lines), 3)
            r41 = next(r for r in hl_lines if r["fsid"] == "fs1001")
            self.assertEqual(r41["oppslag"], "oppslag_4_1")
            self.assertEqual(r41["consensus_data"]["side_1"]["gate_navn"], "Storgata")
            self.assertEqual(r41["consensus_data"]["side_1"]["gate_nr"], "12b")
            self.assertEqual(r41["consensus_data"]["side_4"]["bygningen"]["plassering"], "Forgård")
            self.assertEqual(r41["consensus_data"]["side_4"]["bygningen"]["byggemateriale"], "trehus")
            self.assertEqual(r41["source_metadata"]["sides_merged"], ["1", "4"])

            r23 = next(r for r in hl_lines if r["fsid"] == "fs1002")
            self.assertEqual(r23["oppslag"], "oppslag_2_3")
            self.assertEqual(len(r23["consensus_data"]["leiligheter"]), 2)
            self.assertTrue(r23["consensus_data"]["leiligheter"][1]["er_ledig"])
            self.assertEqual(r23["consensus_data"]["antall_beboelsesleiligheter"], "4")
            self.assertEqual(r23["consensus_data"]["herav_kvistleiligheter"], "1")
            self.assertEqual(r23["consensus_data"]["antall_etasjer"], "2")

            rerr = next(r for r in hl_lines if r["fsid"] == "fs1003")
            self.assertEqual(rerr["status"], "error")

            # Verifiser husholdn
            hh_lines = [
                json.loads(l)
                for l in (out_root / "komm" / "0101" / "04hushaldsliste.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(hh_lines), 2)
            h41 = next(r for r in hh_lines if r["fsid"] == "fs2001")
            self.assertEqual(h41["consensus_data"]["side_1"]["husliste_nr"], "92")
            self.assertEqual(h41["consensus_data"]["side_1"]["gate_navn"], "Adelgata")
            self.assertEqual(h41["consensus_data"]["side_1"]["gate_nr"], "6")
            h23 = next(r for r in hh_lines if r["fsid"] == "fs2002")
            # Skjemaekko på paakvist skal vere rensa til None!
            self.assertIsNone(h23["consensus_data"]["hovedhusholdning"]["almindelige_vaerelser"]["kvist"])
            self.assertEqual(h23["consensus_data"]["hovedhusholdning"]["kjokken"], "Eget")

            # Verifiser husoghhl
            land_lines = [
                json.loads(l)
                for l in (out_root / "komm" / "2012" / "04husoghushald.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(land_lines), 2)
            l41 = next(r for r in land_lines if r["fsid"] == "fs3001")
            self.assertEqual(l41["consensus_data"]["side_1"]["nummer_type"], "matr_lope")
            self.assertEqual(l41["consensus_data"]["side_1"]["samlet_bosatt_pa_stedet"], "7")
            l23 = next(r for r in land_lines if r["fsid"] == "fs3002")
            self.assertEqual(len(l23["consensus_data"]["husholdninger"]), 2)

    def test_converts_personse_by_land_and_land_nord_streaming(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "batch4"
            out_root = Path(tmp) / "odta" / "1920"
            src_dir.mkdir(parents=True)

            rows = [
                # 1. By (1301 Bergen) side 1 + side 2
                {
                    "transcription": {
                        "personseddelNr": "1",
                        "by": "Bergens",
                        "tellingskretsNr": "95",
                        "huslisteNr": "7",
                        "husholdningslisteNr": "2",
                        "fulltNavn": "Maren Anna Iversen",
                        "kjonn": "Kvinnekjønn",
                        "fodselsdag": "4de Marts",
                        "fodselsar": "1857",
                        "fodested": "Sparbu",
                        "sivilstand": {"ugift": None, "gift": None, "enke": "Enke", "enkemann": None, "separertEtterBevilling": None, "lovligFraskilt": None},
                        "forGifteKvinner": {"naarGift": None, "samletAntallBarnIEkteskapet": "3", "heravILive": "2"},
                        "levevei": "Understøttet",
                        "arbeidsgiver": {"hvemArbeiderDuFor": "Ingen", "anvenderLeiletArbeidshjelp": "Nei"},
                        "bierhverv": None,
                    },
                    "metadata": {"kommnr": "1301", "area_type": "urban", "fsid": "fs_b1", "side": "1", "conf": 1.0, "job_id": "10"},
                },
                {
                    "transcription": {
                        "forsorgersHovederhverv": "Formann",
                        "helseTilstand": {"blind": None, "dovstum": None, "sinnssyk": None, "aandssvak": None, "legemligVanfor": None, "syk": "Skarlagensfeber", "hjemstavnskommune": "Bergen"},
                        "helseOpprinnelse": {"medfodt": None, "alderFremtraadte": "Forbigående"},
                        "arbeidsevne": {"arbeidsdyktig": "Arbeidsdyktig", "vesentligNedsattArbeidsevne": None, "heltArbeidsudyktig": None},
                        "statsborgerskap": "Norge",
                        "amerikaOpphold": {"aarReistFraNorge": None, "aarHjemkommet": None},
                        "trossamfund": "Statskirken",
                        "stillingIHusholdningen": {
                            "hovedperson": None, "hustru": None, "sonn": "Sønn", "datter": None, "tjener": None,
                            "losjerende": {"medFullKost": None, "medDelvísKost": "med delvis kost", "utenKost": None},
                            "besokende": None,
                        },
                        "fastBosattIHuset": "ja",
                        "hvilkenBosatt": None,
                        "tilstedeNattTil1Desember": "nei",
                        "antageligOpholdssted": "Haukeland Sykehus",
                        "nasjonalitet": None,
                        "dagligSprog": None,
                    },
                    "metadata": {"kommnr": "1301", "area_type": "urban", "fsid": "fs_b2", "side": "2", "conf": 0.99, "job_id": "10"},
                },
                # 2. Land sør (1555) side 1
                {
                    "transcription": {
                        "personseddelNr": "4",
                        "herred": "Edøy",
                        "tellingskretsNr": "2",
                        "husOgHusholdningslisteNr": "11",
                        "gaardsNr": "5",
                        "bruksNr": "2",
                        "fulltNavn": "Ola Nordmann",
                        "kjonn": "Mannkjønn",
                        "fodselsdag": "1/5",
                        "fodselsar": "1880",
                        "fodested": "Edøy",
                        "sivilstand": {"ugift": "false", "gift": "true", "enke": "false", "enkemann": "false", "separertEtterBevilling": "false", "lovligFraskilt": "false"},
                        "forGifteKvinner": {},
                        "levevei": "Gaardbruker",
                        "arbeidsgiver": {"hvemArbeiderDuFor": "Selv", "anvenderLeiletArbeidshjelp": "Ja"},
                        "bierhverv": "Fisker",
                    },
                    "metadata": {"kommnr": "1555", "area_type": "rural", "fsid": "fs_s1", "side": "1", "conf": 0.99, "job_id": "11"},
                },
                # 3. Land nord (2012 Finnmark -> matr_lope + 17a/17b) side 1 + side 2
                {
                    "transcription": {
                        "personseddelNr": "6",
                        "herred": "Alta",
                        "tellingskretsNr": "6",
                        "husOgHusholdningslisteNr": "28",
                        "gaardsNr": "44",
                        "bruksNr": "9",
                        "fulltNavn": "Nils Nilsen",
                        "kjonn": "Mannkjønn",
                        "fodselsdag": "28/4",
                        "fodselsar": "1898",
                        "fodested": "Alta",
                        "sivilstand": {"ugift": "true", "gift": "false"},
                        "forGifteKvinner": {},
                        "levevei": "Fisker",
                        "arbeidsgiver": {"hvemArbeiderDuFor": None, "anvenderLeiletArbeidshjelp": "Nei"},
                        "bierhverv": None,
                    },
                    "metadata": {"kommnr": "2012", "area_type": "rural", "fsid": "fs_n1", "side": "1", "conf": 1.0, "job_id": "12"},
                },
                {
                    "transcription": {
                        "forsorgersHovederhverv": "Fisker",
                        "helseTilstand": {"legemligVanfor": "Legemlig vanfør", "hjemstavnskommune": "Alta"},
                        "helseOpprinnelse": {"medfodt": None, "alderFremtraadte": "2 aars alderen"},
                        "arbeidsevne": {"vesentligNedsattArbeidsevne": "Vesentlig nedsatt arbeidsevne"},
                        "statsborgerskap": "Norge",
                        "amerikaOpphold": {},
                        "trossamfund": "Statskirken",
                        "stillingIHusholdningen": {"hovedperson": "Hovedperson"},
                        "fastBosattIHuset": "ja",
                        "tilstedeNattTil1Desember": "ja",
                        "nasjonalitet": "Norsk",
                        "dagligSprog": "Norsk",
                    },
                    "metadata": {"kommnr": "2012", "area_type": "rural", "fsid": "fs_n2", "side": "2", "conf": 1.0, "job_id": "12"},
                },
                # 4. Parse error
                {
                    "transcription": {"_parse_error": True, "raw": "{trunc"},
                    "metadata": {"kommnr": "2012", "area_type": "rural", "fsid": "fs_n3", "side": "2", "conf": 0.5, "job_id": "12"},
                },
            ]
            (src_dir / "personse_000_test.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )

            summary = convert_batch4_all(src_dir, out_root, prefixes=["personse"])
            self.assertEqual(summary["total_validation_errors"], 0)
            ds = summary["datasets"][0]
            self.assertEqual(ds["status_counts"], {"error": 1, "ok": 5})

            # Bergen (by)
            b_recs = [
                json.loads(l)
                for l in (out_root / "komm" / "1301" / "05personseddel.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(b_recs), 2)
            self.assertEqual(b_recs[0]["template_id"], "05personseddel_by")
            self.assertEqual(b_recs[0]["consensus_data"]["q2_kjonn"], "K")
            self.assertEqual(b_recs[0]["consensus_data"]["q5a_sivilstand"], "enke")
            self.assertFalse(b_recs[0]["consensus_data"]["q7b_leiet_arbeidshjelp"])
            self.assertEqual(b_recs[1]["consensus_data"]["q10a_helse_tilstand"], ["Skarlagensfeber"])
            self.assertEqual(b_recs[1]["consensus_data"]["q11_arbeidsevne"], "arbeidsdyktig")
            self.assertIn("delvis kost", b_recs[1]["consensus_data"]["q15_stilling_i_husholdningen"])
            self.assertTrue(b_recs[1]["consensus_data"]["q16a_fast_bosatt"])
            self.assertFalse(b_recs[1]["consensus_data"]["q16b_tilstede_natt_til_1_des"])
            self.assertNotIn("q17a_nasjonalitet", b_recs[1]["consensus_data"])

            # 1555 (land sør)
            s_recs = [
                json.loads(l)
                for l in (out_root / "komm" / "1555" / "05personseddel.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(s_recs[0]["template_id"], "05personseddel_land")
            self.assertEqual(s_recs[0]["consensus_data"]["nummer_type"], "gards_bruks")
            self.assertEqual(s_recs[0]["consensus_data"]["q5a_sivilstand"], "gift")
            self.assertTrue(s_recs[0]["consensus_data"]["q7b_leiet_arbeidshjelp"])

            # 2012 (Finnmark land nord -> matr_lope + 17a/17b)
            n_recs = [
                json.loads(l)
                for l in (out_root / "komm" / "2012" / "05personseddel.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(n_recs), 3)
            self.assertEqual(n_recs[0]["template_id"], "05personseddel_land_nord")
            self.assertEqual(n_recs[0]["consensus_data"]["nummer_type"], "matr_lope")
            self.assertEqual(n_recs[1]["consensus_data"]["q11_arbeidsevne"], "vesentlig_nedsatt")
            self.assertTrue(n_recs[1]["consensus_data"]["q17_trykt_pa_skjema"])
            self.assertEqual(n_recs[1]["consensus_data"]["q17a_nasjonalitet"], "Norsk")
            self.assertEqual(n_recs[1]["consensus_data"]["q17b_hjemmesprak"], "Norsk")
            self.assertEqual(n_recs[2]["status"], "error")

    def test_export_ensemble_to_odta_routes_levels_and_validates(self) -> None:
        from py_scripts.census1920.taxonomy import resolve_template_path_by_id
        from py_scripts.census1920.templates import load_template

        def _mal_data(tid: str, opp: str) -> dict:
            t = load_template(resolve_template_path_by_id(tid))
            return json.loads(json.dumps(t["oppslag"][opp]["output_mal"]["data"]))

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "muni_ensemble"
            out_root = Path(tmp) / "odta" / "1920"
            (src / "fylke_01").mkdir(parents=True)

            cons_rows = [
                {
                    "job_key": "0101/Hovedliste/no-a1450-ft10101601250932.jpg",
                    "image": "/scan2/cens/daimg/1920/muni/0101/Hovedliste/no-a1450-ft10101601250932.jpg",
                    "knr": "0101",
                    "level": "01hovedliste",
                    "template_id": "01hovedliste_by",
                    "oppslag": "side_1",
                    "status": "ok",
                    "sidetype": "skjema",
                    "ekskluder": False,
                    "votes_total": 3,
                    "votes_ok": 3,
                    "votes_used": 3,
                    "models_used": ["m1", "m2", "m3"],
                    "consensus_data": _mal_data("01hovedliste_by", "side_1"),
                    "agreement_score": 0.99,
                    "needs_review": False,
                    "conflict_count": 0,
                },
                # 01_02_blanda med 01hovedliste_land skal rutast til 01hovedliste.jsonl
                {
                    "job_key": "0111/Blanda/no-a1450-ft999.jpg",
                    "image": "/scan2/cens/daimg/1920/muni/0111/Blanda/no-a1450-ft999.jpg",
                    "knr": "0111",
                    "level": "01_02_blanda",
                    "template_id": "01hovedliste_land",
                    "oppslag": "side_1",
                    "status": "ok",
                    "sidetype": "skjema",
                    "ekskluder": False,
                    "consensus_data": _mal_data("01hovedliste_land", "side_1"),
                },
                {
                    "job_key": "0101/Kretsliste/no-a1450-ft10101601250935.jpg",
                    "image": "/scan2/cens/daimg/1920/muni/0101/Kretsliste/no-a1450-ft10101601250935.jpg",
                    "knr": "0101",
                    "level": "02kretsliste",
                    "template_id": "02kretsliste_by",
                    "oppslag": "side_1",
                    "status": "ok",
                    "sidetype": "skjema",
                    "ekskluder": False,
                    "consensus_data": _mal_data("02kretsliste_by", "side_1"),
                },
                {
                    "job_key": "0101/Sammendrag/no-a1450-ft888.jpg",
                    "image": "/scan2/cens/daimg/1920/muni/0101/Sammendrag/no-a1450-ft888.jpg",
                    "knr": "0101",
                    "level": "09sammendrag",
                    "template_id": "09sammendrag",
                    "oppslag": "standard",
                    "status": "ok",
                    "sidetype": "skjema",
                    "ekskluder": False,
                    "consensus_data": _mal_data("09sammendrag", "standard"),
                },
            ]
            (src / "fylke_01" / "consensus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in cons_rows) + "\n",
                encoding="utf-8",
            )

            summary = export_ensemble_to_odta(src, out_root)
            self.assertEqual(summary["total_output_records"], 4)
            self.assertEqual(summary["total_validation_errors"], 0)
            self.assertTrue((out_root / "komm" / "0101" / "01hovedliste.jsonl").is_file())
            self.assertTrue((out_root / "komm" / "0101" / "02kretsliste.jsonl").is_file())
            self.assertTrue((out_root / "komm" / "0101" / "09sammendrag.jsonl").is_file())
            self.assertTrue((out_root / "komm" / "0111" / "01hovedliste.jsonl").is_file())

            h1 = json.loads((out_root / "komm" / "0101" / "01hovedliste.jsonl").read_text().splitlines()[0])
            self.assertEqual(h1["fsid"], "ft10101601250932")
            self.assertEqual(h1["source_metadata"]["source"], "muni_ensemble")
            self.assertEqual(h1["source_metadata"]["agreement_score"], 0.99)

    def test_blank_personse_side2_and_merge_batches_to_sams(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src0 = tmp_p / "raw_b0"
            src1 = tmp_p / "raw_b1"
            src4 = tmp_p / "raw_b4"
            for d in (src0, src1, src4):
                d.mkdir(parents=True)

            def _p_rows(name: str, statsb: str, *, parse_err_s1: bool = False) -> list[dict]:
                s1 = (
                    {"_parse_error": True, "raw": "{bad"}
                    if parse_err_s1
                    else {
                        "personseddelNr": "1",
                        "by": "Halden",
                        "tellingskretsNr": "1",
                        "huslisteNr": "2",
                        "husholdningslisteNr": "1",
                        "fulltNavn": name,
                        "kjonn": "Mannkjønn",
                        "fodselsdag": "1/1",
                        "fodselsar": "1890",
                        "fodested": "Halden",
                        "sivilstand": {"gift": "true"},
                        "forGifteKvinner": {},
                        "levevei": "Smed",
                        "arbeidsgiver": {"hvemArbeiderDuFor": "Selv", "anvenderLeiletArbeidshjelp": "Nei"},
                        "bierhverv": None,
                    }
                )
                s2 = {
                    "forsorgersHovederhverv": None,
                    "helseTilstand": {},
                    "helseOpprinnelse": {},
                    "arbeidsevne": {"arbeidsdyktig": "Arbeidsdyktig"},
                    "statsborgerskap": statsb,
                    "amerikaOpphold": {},
                    "trossamfund": "Statskirken",
                    "stillingIHusholdningen": {"hovedperson": "Hovedperson"},
                    "fastBosattIHuset": "ja",
                    "tilstedeNattTil1Desember": "ja",
                }
                return [
                    {"transcription": s1, "metadata": {"kommnr": "0101", "area_type": "urban", "fsid": "fs1", "side": "1", "conf": 1.0, "job_id": "1"}},
                    {"transcription": s2, "metadata": {"kommnr": "0101", "area_type": "urban", "fsid": "fs2", "side": "2", "conf": 1.0, "job_id": "1"}},
                ]

            # batch0 har forskuva side 2 ("Statskirken" i statsborgerskap), men god side 1
            (src0 / "personse_000.jsonl").write_text(
                "\n".join(json.dumps(r) for r in _p_rows("Ole Olsen", "Statskirken")) + "\n", encoding="utf-8"
            )
            (src1 / "personse_000.jsonl").write_text(
                "\n".join(json.dumps(r) for r in _p_rows("Ole Olsen", "Norge")) + "\n", encoding="utf-8"
            )
            (src4 / "personse_000.jsonl").write_text(
                "\n".join(json.dumps(r) for r in _p_rows("Ola Olsen", "Norge", parse_err_s1=False)) + "\n", encoding="utf-8"
            )

            out0 = tmp_p / "tmp_b0"
            out1 = tmp_p / "tmp_b1"
            out4 = tmp_p / "b4"
            convert_batch4_all(src0, out0, prefixes=["personse"], blank_personse_side2=True)
            convert_batch4_all(src1, out1, prefixes=["personse"])
            convert_batch4_all(src4, out4, prefixes=["personse"])

            # Verifiser at batch0 side 2 er blank/ekskludert
            b0_recs = [json.loads(l) for l in (out0 / "komm" / "0101" / "05personseddel.jsonl").read_text().splitlines()]
            s2_b0 = next(r for r in b0_recs if r["oppslag"] == "side_2")
            self.assertEqual(s2_b0["status"], "excluded")
            self.assertIsNone(s2_b0["consensus_data"])

            sams_out = tmp_p / "sams"
            summary = merge_batches_to_sams(
                [("batch4", out4), ("batch1", out1), ("batch0", out0)],
                sams_out,
                workers=1,
            )
            self.assertEqual(summary["total_ok_records"], 2)
            sams_recs = {
                r["oppslag"]: r
                for r in (json.loads(l) for l in (sams_out / "komm" / "0101" / "05personseddel.jsonl").read_text().splitlines())
            }
            # side_1: batch0 + batch1 ("Ole Olsen") vinn 2-1 over batch4 ("Ola Olsen")
            self.assertEqual(sams_recs["side_1"]["votes_used"], 3)
            self.assertEqual(sams_recs["side_1"]["consensus_data"]["q1_fullt_navn"], "Ole Olsen")
            # side_2: berre batch4 + batch1 røystar (batch0 ekskludert) -> 2 røyster, 100% einig om Norge
            self.assertEqual(sams_recs["side_2"]["votes_used"], 2)
            self.assertEqual(sams_recs["side_2"]["batches_used"], ["batch4", "batch1"])
            self.assertEqual(sams_recs["side_2"]["consensus_data"]["q12_statsborgerskap"], "Norge")
            self.assertEqual(sams_recs["side_2"]["agreement_score"], 1.0)


if __name__ == "__main__":
    unittest.main()

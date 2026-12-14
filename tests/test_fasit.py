"""Einingstestar for fasit-konvertering (`fasitg` -> v2.0) og CER/WER-evaluering."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from py_scripts.census1920.fasit import (
    convert_fasitg_to_v2,
    evaluate_against_fasit,
    is_core_field,
    levenshtein_distance,
)


class TestFasitModule(unittest.TestCase):
    def test_levenshtein_distance_chars_and_words(self) -> None:
        self.assertEqual(levenshtein_distance("Halden", "Halden"), 0)
        self.assertEqual(levenshtein_distance("Hølen", "Hölen"), 1)
        self.assertEqual(levenshtein_distance(["Ole", "Hansen"], ["Ola", "Hansen"]), 1)

    def test_convert_fasitg_and_evaluate_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fasitg = tmp_p / "fasitg" / "1920" / "0204" / "05person"
            fasitg.mkdir(parents=True)
            sample = {
                "fasit_meta": {
                    "status": "OK",
                    "bilete": [
                        {"side": 1, "kjelde_urn": "https://urn.digitalarkivet.no/URN:NBN:no-a1450-fs10761728900015.jpg"},
                        {"side": 2, "kjelde_urn": "https://urn.digitalarkivet.no/URN:NBN:no-a1450-fs10761728900016.jpg"},
                    ],
                    "usikre_felt": [],
                },
                "hodeinfo": {
                    "personsedl_nr": 8,
                    "telling_by": "Hølen",
                    "tellekrets_nr": 1,
                    "husliste_nr": 4,
                    "husholdliste_nr": 1,
                },
                "sporsmaal_svar": {
                    "fullt_navn": "Herdis Moe",
                    "kjonn_valg": "kvinne",
                    "fodselsdag": 12,
                    "fodselsmaaned": "mars",
                    "fodselsaar": 1903,
                    "fodested": "Hølen",
                    "sivilstand": "ugift",
                    "levevei_hoved": "Tjenestepike",
                    "arbeider_for": "Kjøbmand",
                    "leiet_hjelp": "nei",
                    "arbeidsevne": "arbeidsdyktig",
                    "statsborgerskap": "Norge",
                    "trossamfunn": "Statskirken",
                    "stilling_hush": "tjener",
                    "fast_bosatt": "ja",
                    "tilstede_natt": "ja",
                },
            }
            (fasitg / "fs10761728900015.json").write_text(
                json.dumps(sample, ensure_ascii=False), encoding="utf-8"
            )

            fasit_dir = tmp_p / "data" / "fasit"
            conv = convert_fasitg_to_v2(tmp_p / "fasitg", fasit_dir)
            self.assertEqual(conv["fasit_sets"], 1)
            self.assertEqual(conv["fasit_pages"], 2)
            self.assertEqual(conv["validation_errors"], 0)

            # Simuler prediksjonar (éin perfekt modell + éin med liten skrivefeil)
            votes_path = tmp_p / "votes.jsonl"
            pred1 = {
                "job_key": "0204/personse/no-a1450-fs10761728900015.jpg",
                "fsid": "fs10761728900015",
                "oppslag": "side_1",
                "target_label": "modell_A",
                "status": "ok",
                "consensus_data": {
                    "personseddel_nr": "8",
                    "by": "Hølen",
                    "tellingskrets_nr": "1",
                    "husliste_nr": "4",
                    "husholdningsliste_nr": "1",
                    "q1_fullt_navn": "Herdis Moe",
                    "q2_kjonn": "K",
                    "q3_fodselsdag": "12 mars",
                    "q3_fodselsaar": "1903",
                    "q4_fodested": "Hølen",
                    "q5a_sivilstand": "ugift",
                    "q6_levevei": "Tjenestepike",
                    "q7a_arbeidsgiver": "Kjøbmand",
                    "q7b_leiet_arbeidshjelp": False,
                },
            }
            pred2 = dict(pred1)
            pred2["target_label"] = "modell_B"
            pred2["consensus_data"] = dict(pred1["consensus_data"], q1_fullt_navn="Herdis Mo", q6_levevei="Tjenestepige")
            votes_path.write_text(
                json.dumps(pred1, ensure_ascii=False) + "\n" + json.dumps(pred2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            eval_dir = tmp_p / "eval"
            ev = evaluate_against_fasit(votes_path, fasit_dir, out_dir=eval_dir)
            self.assertEqual(ev["unique_fasit_pages_matched"], 1)
            self.assertEqual(ev["matched_evaluations"], 2)
            by_m = {m["model"]: m for m in ev["models"]}
            self.assertEqual(by_m["modell_A"]["norm_rate"], 1.0)
            self.assertEqual(by_m["modell_A"]["anls"], 1.0)
            self.assertEqual(by_m["modell_A"]["f1"], 1.0)
            self.assertLess(by_m["modell_B"]["norm_rate"], 1.0)
            self.assertLess(by_m["modell_B"]["anls"], 1.0)
            self.assertGreater(by_m["modell_B"]["anls"], 0.7)
            self.assertTrue((eval_dir / "fasit_eval_report.md").is_file())
            self.assertTrue((eval_dir / "fasit_eval_errors.jsonl").is_file())

            # Kjernefelt skal hoppe over q7a_arbeidsgiver og q7b_leiet_arbeidshjelp
            ev_core = evaluate_against_fasit(votes_path, fasit_dir, core_fields=True)
            by_mc = {m["model"]: m for m in ev_core["models"]}
            self.assertLess(by_mc["modell_A"]["fields"], by_m["modell_A"]["fields"])
            self.assertTrue(is_core_field("05personseddel", "side_1", "q6_levevei", "q6_levevei"))
            self.assertFalse(is_core_field("05personseddel", "side_1", "q7a_arbeidsgiver", "q7a_arbeidsgiver"))
            self.assertTrue(is_core_field("02kretsliste", "side_2_3", "rader[0].husliste_nr", "rader[].husliste_nr"))
            self.assertFalse(is_core_field("02kretsliste", "side_2_3", "sum_bosatt_pa_stedet", "sum_bosatt_pa_stedet"))
            self.assertTrue(is_core_field("04husoghushald", "oppslag_2_3", "husholdninger[0].antall_kjokkener", "husholdninger[].antall_kjokkener"))
            self.assertFalse(is_core_field("04husoghushald", "oppslag_2_3", "husholdninger[1].antall_kjokkener", "husholdninger[].antall_kjokkener"))


if __name__ == "__main__":
    unittest.main()

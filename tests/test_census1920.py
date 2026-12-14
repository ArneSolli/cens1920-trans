"""Einingstestar for census1920 (taksonomi, templates, geometri og JSON-validering)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from py_scripts.census1920 import (
    area_type,
    build_transcription_prompts,
    extract_json_object,
    inspect_image_geometry,
    is_by,
    load_template,
    normalize_level,
    resolve_template_id,
    resolve_template_path,
    uses_nord_17ab,
    validate_template_dict,
    validate_transcription_output,
)
from py_scripts.config import find_project_root


class TestCensus1920(unittest.TestCase):
    def test_by_and_land_classification(self) -> None:
        self.assertTrue(is_by("0204"))
        self.assertTrue(is_by("0202"))
        self.assertTrue(is_by("0803"))
        self.assertTrue(is_by("2001"))
        self.assertFalse(is_by("0431"))
        self.assertFalse(is_by("0931"))
        self.assertFalse(is_by("1523"))
        self.assertFalse(is_by("2012"))
        self.assertEqual(area_type("0204"), "by")
        self.assertEqual(area_type("2012"), "land")

    def test_nord_17ab_prefixes(self) -> None:
        for knr in ("0431", "1652", "1722", "1815", "1920", "2012"):
            self.assertTrue(uses_nord_17ab(knr), knr)
        for knr in ("0204", "0603", "0931", "1523"):
            self.assertFalse(uses_nord_17ab(knr), knr)

    def test_level_aliases_and_template_resolution(self) -> None:
        self.assertEqual(normalize_level("Hovedliste"), "01hovedliste")
        self.assertEqual(normalize_level("Kretslister"), "02kretsliste")
        self.assertEqual(normalize_level("Huslister"), "03husliste")
        self.assertEqual(normalize_level("Husholdningslister", knr="0202"), "04hushaldsliste")
        self.assertEqual(normalize_level("Hus- og husholdningslister"), "04husoghushald")
        self.assertEqual(normalize_level("personse"), "05personseddel")
        self.assertEqual(normalize_level("Skipslister"), "07skipsliste")
        self.assertEqual(normalize_level("Korespondanse"), "08korrespondanse")
        self.assertEqual(normalize_level("Brev fra Det Statistiske Centralbyrå"), "08korrespondanse")
        self.assertEqual(normalize_level("Hovedsammendrag"), "09sammendrag")
        self.assertEqual(normalize_level("Sammendrag"), "09sammendrag")
        self.assertEqual(normalize_level("Kart over tellingskretsene"), "10kart")
        self.assertEqual(normalize_level("Huslister og husholdningslister"), "03_04_by_blanda")
        self.assertEqual(normalize_level("Rekonstruerte kretslister"), "02kretsliste")
        self.assertEqual(
            normalize_level("Hus- og husholdningslister (mesteparten mangler)"),
            "04husoghushald",
        )
        self.assertEqual(
            normalize_level("Personsedler (kun to sedler bevart)"),
            "05personseddel",
        )
        self.assertEqual(normalize_level("Matrikkel", allow_diverse=True), "90diverse")

        self.assertEqual(resolve_template_id("0204", "personse"), "05personseddel_by")
        self.assertEqual(resolve_template_id("0931", "Personsedler"), "05personseddel_land")
        self.assertEqual(resolve_template_id("2012", "Personsedler"), "05personseddel_land_nord")
        self.assertEqual(resolve_template_id("0431", "Personsedler"), "05personseddel_land_nord")
        self.assertEqual(resolve_template_id("2001", "Skipslister"), "07skipsliste")
        self.assertEqual(resolve_template_id("0603", "Korrespondanse"), "08korrespondanse")
        self.assertEqual(resolve_template_id("0204", "Sammendrag"), "09sammendrag")
        self.assertEqual(resolve_template_id("2012", "Sammendrag"), "09sammendrag")

    def test_all_templates_are_valid(self) -> None:
        root = find_project_root()
        tdir = root / "templates" / "census1920"
        files = sorted(tdir.glob("*.json"))
        self.assertEqual(len(files), 13)
        for path in files:
            tmpl = load_template(path)
            errs = validate_template_dict(tmpl)
            self.assertEqual(errs, [], f"{path.name}: {errs}")

    def test_prompt_builder_and_json_validation(self) -> None:
        tpath = resolve_template_path("2012", "05personseddel")
        tmpl = load_template(tpath)
        sys_p, usr_p = build_transcription_prompts(tmpl, "side_2", knr="2012")
        self.assertIn("1920", sys_p)
        self.assertIn("q17a_nasjonalitet", usr_p)

        raw = '```json\n' + json.dumps(tmpl["oppslag"]["side_2"]["output_mal"]) + "\n```"
        parsed = extract_json_object(raw)
        self.assertEqual(validate_transcription_output(parsed, tmpl, "side_2"), [])

        excluded = {"sidetype": "skilleark", "ekskluder": True, "oppslag": None, "data": None}
        self.assertEqual(validate_transcription_output(excluded, tmpl, "side_2"), [])

        # Avsluttande komma før } eller ] skal bli rydda opp automatisk
        trailing = '{"sidetype": "skjema", "ekskluder": false, "data": {"rader": [{"a": 1,},],}}'
        repaired = extract_json_object(trailing)
        self.assertEqual(repaired["data"]["rader"][0]["a"], 1)

    def test_sample_jpeg_geometry_distinguishes_strip_vs_sheet(self) -> None:
        root = find_project_root()
        samples = root / "data" / "schema_samples"
        strip = samples / "by/09sammendrag/0204_strimmel_no-a1450-ft10101601271033.jpg"
        sheet = samples / "land/09sammendrag/0431_ark_no-a1450-fs10101705021232.jpg"
        spread = samples / "land/04husoghushald/0431_s4_1_no-a1450-fs10171711152326.jpg"
        if strip.is_file() and sheet.is_file() and spread.is_file():
            g_strip = inspect_image_geometry(strip)
            g_sheet = inspect_image_geometry(sheet)
            g_spread = inspect_image_geometry(spread)
            self.assertEqual(g_strip.layout_hint, "smal_strimmel")
            self.assertEqual(g_strip.estimated_sammendrag_columns, 1)
            self.assertEqual(g_sheet.estimated_sammendrag_columns, 2)
            self.assertEqual(g_spread.layout_hint, "landskap_oppslag")

    def test_generate_template_from_images(self) -> None:
        import json
        import tempfile
        from types import SimpleNamespace
        from pathlib import Path
        from py_scripts.census1920.templates import generate_template_from_images

        fake_tmpl = {
            "meta": {
                "id": "demo_skjema",
                "niva": "demo_skjema",
                "omrade": "by",
                "skjemanavn": "Demo",
                "versjon": "2.0",
                "fysiske_oppslag": ["standard"],
            },
            "prompt_reglar": ["Returner KUN gyldig JSON."],
            "oppslag": {
                "standard": {
                    "beskrivelse": "Demo",
                    "output_mal": {"sidetype": "skjema", "ekskluder": False, "oppslag": "standard", "data": {"navn": None}},
                }
            },
        }

        class FakeClient:
            def chat(self, **kwargs):
                return SimpleNamespace(text=json.dumps(fake_tmpl))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            img = p / "sample.jpg"
            img.write_bytes(b"fakejpg")
            out = p / "demo.json"
            res = generate_template_from_images(FakeClient(), [img], template_id="demo_skjema", niva="demo_skjema", omrade="by", out_path=out)
            self.assertEqual(res["meta"]["id"], "demo_skjema")
            self.assertTrue(out.is_file())


if __name__ == "__main__":
    unittest.main()

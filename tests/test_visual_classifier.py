"""Einingstestar for rask, LLM-fri biletklassifisering (64x64 miniatyrkorrelasjon)."""

from __future__ import annotations

import unittest
from pathlib import Path

from py_scripts.census1920.visual_classifier import (
    FastVisualClassifier,
    build_prototype_library,
)
from py_scripts.config import find_project_root


class TestVisualClassifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = find_project_root()
        cls.samples_dir = cls.root / "data" / "schema_samples"
        cls.manifest = cls.samples_dir / "manifest.json"
        cls.prototypes = build_prototype_library(cls.manifest)
        cls.clf = FastVisualClassifier(cls.prototypes)

    def test_meta_skilleark_blank_and_arkivnotat_excluded(self) -> None:
        skilleark = self.samples_dir / "meta_skilleark/0431_skilleark_no-a1450-fs10171711152324.jpg"
        blank = self.samples_dir / "meta_skilleark/0431_blank_no-a1450-fs10171711152325.jpg"
        notat = self.samples_dir / "meta_skilleark/2012_arkivnotat_no-a1450-fs10151708868040.jpg"

        r1 = self.clf.classify(skilleark, knr="0431", expected_level="04husoghushald")
        self.assertTrue(r1.ekskluder)
        self.assertEqual(r1.sidetype, "skilleark")

        r2 = self.clf.classify(blank, knr="0431", expected_level="04husoghushald")
        self.assertTrue(r2.ekskluder)
        self.assertEqual(r2.sidetype, "blank")

        r3 = self.clf.classify(notat, knr="2012", expected_level="05personseddel")
        self.assertTrue(r3.ekskluder)

    def test_distinguishes_4_1_vs_2_3_and_mixed_by_forms(self) -> None:
        hus_4_1 = self.samples_dir / "by/03husliste/0204_s4_1_no-a1450-fs11217090406845.jpg"
        hus_2_3 = self.samples_dir / "by/03husliste/0204_s2_3_no-a1450-fs11217090406846.jpg"
        hush_4_1 = self.samples_dir / "by/04hushaldsliste/0202_s4_1_no-a1450-fs10171811849680.jpg"
        hush_2_3 = self.samples_dir / "by/04hushaldsliste/0202_s2_3_no-a1450-fs10171811849681.jpg"

        r_h41 = self.clf.classify(hus_4_1, knr="0204", expected_level="03_04_by_blanda")
        self.assertEqual(r_h41.template_id, "03husliste_by")
        self.assertEqual(r_h41.oppslag, "oppslag_4_1")

        r_h23 = self.clf.classify(hus_2_3, knr="0204", expected_level="03_04_by_blanda")
        self.assertEqual(r_h23.template_id, "03husliste_by")
        self.assertEqual(r_h23.oppslag, "oppslag_2_3")

        r_hh41 = self.clf.classify(hush_4_1, knr="0202", expected_level="03_04_by_blanda")
        self.assertEqual(r_hh41.template_id, "04hushaldsliste_by")
        self.assertEqual(r_hh41.oppslag, "oppslag_4_1")

        r_hh23 = self.clf.classify(hush_2_3, knr="0202", expected_level="03_04_by_blanda")
        self.assertEqual(r_hh23.template_id, "04hushaldsliste_by")
        self.assertEqual(r_hh23.oppslag, "oppslag_2_3")

    def test_detects_q17ab_on_personseddel_side_2(self) -> None:
        s2_no17 = self.samples_dir / "land/05personseddel/0431_s2_no-a1450-fs10771817022922.jpg"
        s2_with17 = self.samples_dir / "land/05personseddel/2012_s2_nord17_no-a1450-fs10151708868042.jpg"

        r_no = self.clf.classify(
            s2_no17,
            knr="0431",
            expected_level="05personseddel",
            exclude_source_sample="land/05personseddel/0431_s2_no-a1450-fs10771817022922.jpg",
        )
        self.assertEqual(r_no.oppslag, "side_2")
        self.assertFalse(r_no.har_17ab)

        r_yes = self.clf.classify(
            s2_with17,
            knr="2012",
            expected_level="05personseddel",
            exclude_source_sample="land/05personseddel/2012_s2_nord17_no-a1450-fs10151708868042.jpg",
        )
        self.assertEqual(r_yes.oppslag, "side_2")
        self.assertTrue(r_yes.har_17ab)


if __name__ == "__main__":
    unittest.main()

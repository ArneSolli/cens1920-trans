"""Einingstestar for Del A sekvens- og paringskontroll (sequence.py)."""

from __future__ import annotations

import unittest

from py_scripts.census1920.sequence import (
    extract_urn_id,
    validate_classification_records,
    validate_folder_sequence,
)


def _rec(
    urn_num: int,
    oppslag: str | None,
    *,
    sidetype: str = "skjema",
    ekskluder: bool = False,
    knr: str = "0431",
    level: str = "04husoghushald",
    template_id: str | None = "04husoghushald_land",
    width: int = 2010,
    height: int = 1536,
    luma: float = 210.0,
    warmth: float = 28.0,
) -> dict:
    fname = f"no-a1450-fs{urn_num}.jpg"
    return {
        "job_key": f"{knr}/{level}/{fname}",
        "image": f"/tmp/{fname}",
        "knr": knr,
        "level": level,
        "source_folder": level,
        "sidetype": sidetype,
        "ekskluder": ekskluder,
        "template_id": None if ekskluder else template_id,
        "oppslag": None if ekskluder else oppslag,
        "har_17ab": None,
        "needs_review": False,
        "geometry": {"width": width, "height": height, "aspect_ratio": round(width / height, 3)},
        "paper_luma": luma,
        "paper_warmth": warmth,
    }


class TestSequenceValidator(unittest.TestCase):
    def test_extract_urn_id(self) -> None:
        self.assertEqual(
            extract_urn_id("no-a1450-fs10171711152326.jpg"),
            ("fs", 10171711152326, "no-a1450-fs10171711152326.jpg"),
        )
        self.assertEqual(
            extract_urn_id("/a/b/URN_NBN_no-a1450-ft10101601271034.jpg"),
            ("ft", 10101601271034, "URN_NBN_no-a1450-ft10101601271034.jpg"),
        )

    def test_clean_pairs_with_skilleark_and_blank(self) -> None:
        recs = [
            _rec(100000001, None, sidetype="skilleark", ekskluder=True),
            _rec(100000002, None, sidetype="blank", ekskluder=True),
            _rec(100000003, "oppslag_4_1"),
            _rec(100000004, "oppslag_2_3"),
            _rec(100000005, "oppslag_4_1"),
            _rec(100000006, "oppslag_2_3"),
        ]
        res = validate_folder_sequence(recs, knr="0431", level="04husoghushald", source_folder="Hus")
        self.assertEqual(res["pairs_count"], 2)
        self.assertEqual(res["clean_pairs"], 2)
        self.assertEqual(res["hard_anomaly_count"], 0)
        self.assertFalse(res["odd_folder_count"])
        self.assertEqual(res["urn_diff_hist"], {"1": 2})

    def test_missing_side_recovers_immediately_without_shifting_next_pair(self) -> None:
        recs = [
            _rec(100000001, "side_1", level="05personseddel", template_id="05personseddel_land"),
            # side_2 manglar!
            _rec(100000002, "side_1", level="05personseddel", template_id="05personseddel_land"),
            _rec(100000003, "side_2", level="05personseddel", template_id="05personseddel_land"),
        ]
        res = validate_folder_sequence(recs, knr="0431", level="05personseddel", source_folder="Personsedler")
        self.assertEqual(res["pairs_count"], 1)
        self.assertEqual(res["hard_anomaly_count"], 1)
        self.assertEqual(res["hard_anomalies"][0]["type"], "orphan_first")
        self.assertTrue(res["odd_folder_count"])

    def test_urn_gap_and_paper_drift_are_soft_warnings_not_hard_errors(self) -> None:
        recs = [
            _rec(100000010, "oppslag_4_1", luma=200.0),
            _rec(100000013, "oppslag_2_3", luma=235.0),
        ]
        res = validate_folder_sequence(recs, knr="0431", level="04husoghushald", source_folder="Hus")
        self.assertEqual(res["pairs_count"], 1)
        self.assertEqual(res["hard_anomaly_count"], 0)
        self.assertEqual(res["clean_pairs"], 0)
        self.assertEqual(res["soft_warning_counts"]["urn_gap"], 1)
        self.assertEqual(res["soft_warning_counts"]["paper_luma_drift"], 1)
        self.assertEqual(res["urn_diff_hist"], {"3": 1})

    def test_mixed_by_template_mismatch_is_hard_anomaly(self) -> None:
        recs = [
            _rec(100000020, "oppslag_4_1", knr="0204", level="03_04_by_blanda", template_id="03husliste_by"),
            _rec(100000021, "oppslag_2_3", knr="0204", level="03_04_by_blanda", template_id="04hushaldsliste_by"),
        ]
        report = validate_classification_records(recs)
        self.assertEqual(report["total_hard_anomalies"], 1)
        self.assertEqual(report["hard_anomaly_types"]["template_mismatch"], 1)


if __name__ == "__main__":
    unittest.main()

"""Einingstestar for integrert klassifisering, parallell modellsamanlikning og batch-pipeline."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from py_scripts.census1920.batch import (
    discover_mini_jobs,
    run_batch_transcription,
    run_classify_only,
    summarize_jobs,
)
from py_scripts.census1920.parallel import (
    TranscriptionJob,
    parse_target_spec,
    render_comparison_markdown,
    run_parallel_comparison,
)
from py_scripts.census1920.runner import run_single_sample
from py_scripts.census1920.templates import load_template
from py_scripts.census1920.taxonomy import resolve_template_path
from py_scripts.config import find_project_root
from py_scripts.llm.base import ChatMessage, ChatResponse, LLMClient


class _FakeLLMClient(LLMClient):
    """Deterministisk stub-klient for å teste runner, parallel og batch utan nettverk."""

    def __init__(self, provider: str, model: str, *, q1_name: str = "Ola Nordmann") -> None:
        self.provider_name = provider
        self.model = model
        self.q1_name = q1_name
        self.calls = 0

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        self.calls += 1
        user_text = messages[-1].content
        if "05personseddel_land_nord" in user_text and "side_2" in user_text:
            tmpl = load_template(resolve_template_path("2012", "05personseddel"))
            payload = json.loads(json.dumps(tmpl["oppslag"]["side_2"]["output_mal"]))
            payload["data"]["q12_statsborgerskap"] = "Norge"
            payload["data"]["q17_trykt_pa_skjema"] = True
            payload["data"]["q17a_nasjonalitet"] = "norsk"
        elif "03husliste_by" in user_text and "oppslag_4_1" in user_text:
            tmpl = load_template(resolve_template_path("0204", "03husliste"))
            payload = json.loads(json.dumps(tmpl["oppslag"]["oppslag_4_1"]["output_mal"]))
            payload["data"]["gatenavn_og_nr"] = self.q1_name
        else:
            tmpl = load_template(resolve_template_path("0204", "05personseddel"))
            payload = json.loads(json.dumps(tmpl["oppslag"]["side_1"]["output_mal"]))
            payload["data"]["q1_fullt_navn"] = self.q1_name
        return ChatResponse(
            text=json.dumps(payload, ensure_ascii=False),
            provider=self.provider_name,
            model=self.model,
            usage={"prompt_tokens": 100, "completion_tokens": 50},
        )


class TestRunnerVisualIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = find_project_root()
        cls.samples = cls.root / "data" / "schema_samples"

    def test_visual_classifier_excludes_skilleark_without_calling_llm(self) -> None:
        skilleark = self.samples / "meta_skilleark/0431_skilleark_no-a1450-fs10171711152324.jpg"
        fake = _FakeLLMClient("kix", "uib/qwen4-35b")
        res = run_single_sample(
            image_path=skilleark,
            knr="0431",
            level="04husoghushald",
            classifier_mode="hybrid",
            client=fake,
        )
        self.assertEqual(res["status"], "excluded")
        self.assertEqual(res["classifier_used"], "visual")
        self.assertEqual(res["transcription"]["sidetype"], "skilleark")
        self.assertEqual(fake.calls, 0)

    def test_visual_classifier_routes_mixed_by_folder_and_transcribes(self) -> None:
        hus_4_1 = self.samples / "by/03husliste/0204_s4_1_no-a1450-fs11217090406845.jpg"
        fake = _FakeLLMClient("ollama", "gemma4:12b", q1_name="Storgata 1")
        res = run_single_sample(
            image_path=hus_4_1,
            knr="0204",
            level="Huslister og husholdningslister",
            classifier_mode="visual",
            client=fake,
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["template_id"], "03husliste_by")
        self.assertEqual(res["oppslag"], "oppslag_4_1")
        self.assertEqual(res["classifier_used"], "visual")
        self.assertEqual(fake.calls, 1)

    def test_kart_is_excluded_without_llm(self) -> None:
        any_img = self.samples / "by/05personseddel/0204_s1_no-a1450-fs10761728900001.jpg"
        fake = _FakeLLMClient("kix", "uib/qwen4-35b")
        res = run_single_sample(
            image_path=any_img,
            knr="1562",
            level="Kart",
            classifier_mode="hybrid",
            client=fake,
        )
        self.assertEqual(res["status"], "excluded")
        self.assertEqual(res["transcription"]["sidetype"], "kart")
        self.assertEqual(fake.calls, 0)

    def test_korrespondanse_not_excluded_when_level_is_08korrespondanse(self) -> None:
        brev = self.samples / "felles/08korrespondanse/0603_brev_no-a1450-ft10101601281194.jpg"
        res = run_single_sample(
            image_path=brev,
            knr="0603",
            level="Korrespondanse",
            provider="antigravity",
            classifier_mode="visual",
        )
        self.assertEqual(res["status"], "prompt_bundle")
        self.assertEqual(res["template_id"], "08korrespondanse")
        self.assertEqual(res["oppslag"], "standard")


class TestParallelAndBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = find_project_root()
        cls.samples = cls.root / "data" / "schema_samples"

    def test_parse_target_spec(self) -> None:
        t1 = parse_target_spec("ollama:gemma4:12b")
        self.assertEqual((t1.provider, t1.model, t1.concurrency), ("ollama", "gemma4:12b", 1))

        t2 = parse_target_spec("kix:uib/qwen4-35b@4")
        self.assertEqual((t2.provider, t2.model, t2.concurrency), ("kix", "uib/qwen4-35b", 4))

        t3 = parse_target_spec("kix:uib/kimi-k2@3")
        self.assertEqual((t3.provider, t3.model, t3.concurrency), ("kix", "uib/kimi-k2", 3))

        with self.assertRaises(ValueError):
            parse_target_spec("ollama_without_colon")
        with self.assertRaises(ValueError):
            parse_target_spec("kix:uib/qwen4-35b@0")

    def test_parallel_comparison_and_resume(self) -> None:
        img1 = self.samples / "by/05personseddel/0204_s1_no-a1450-fs10761728900001.jpg"
        img2 = self.samples / "meta_skilleark/0431_skilleark_no-a1450-fs10171711152324.jpg"
        jobs = [
            TranscriptionJob(key="by/s1.jpg", image_path=img1, knr="0204", level="05personseddel"),
            TranscriptionJob(key="meta/skille.jpg", image_path=img2, knr="0431", level="04husoghushald", is_meta=True),
        ]
        targets = [
            parse_target_spec("ollama:gemma4:12b@1"),
            parse_target_spec("kix:uib/qwen4-35b@2"),
        ]

        def _fake_create(provider: str | None = None, *, model: str | None = None, **_kw):
            name = "Kari" if provider == "kix" else "Ola"
            return _FakeLLMClient(provider or "ollama", model or "m", q1_name=name)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "cmp"
            with patch("py_scripts.census1920.parallel.create_client", side_effect=_fake_create):
                report = run_parallel_comparison(jobs, targets, out_dir, classifier_mode="visual")

            self.assertEqual(report["total_jobs"], 2)
            self.assertEqual(len(report["targets"]), 2)
            for row in report["targets"]:
                self.assertEqual(row["ok"], 1)
                self.assertEqual(row["excluded"], 1)
            self.assertEqual(len(report["pairwise_agreement"]), 1)
            pair = report["pairwise_agreement"][0]
            self.assertEqual(pair["shared_ok_images"], 1)
            self.assertIn("q1_fullt_navn", pair["image_diffs"][0]["diff_fields"])
            self.assertTrue((out_dir / "comparison.md").is_file())
            self.assertIn("Modellsamanlikning", render_comparison_markdown(report))

            # Resume-køyring skal ikkje kalle LLM på nytt
            with patch("py_scripts.census1920.parallel.create_client") as mock_create:
                report2 = run_parallel_comparison(jobs, targets, out_dir, classifier_mode="visual", resume=True)
                mock_create.assert_not_called()
                self.assertEqual(report2["total_jobs"], 2)

    def test_batch_discover_classify_and_pooled_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mini = Path(tmp) / "mini"
            (mini / "0204" / "personse").mkdir(parents=True)
            (mini / "0431" / "Hus- og husholdningslister").mkdir(parents=True)
            (mini / "1562" / "Kart").mkdir(parents=True)

            shutil.copy2(
                self.samples / "by/05personseddel/0204_s1_no-a1450-fs10761728900001.jpg",
                mini / "0204" / "personse" / "p1.jpg",
            )
            shutil.copy2(
                self.samples / "meta_skilleark/0431_skilleark_no-a1450-fs10171711152324.jpg",
                mini / "0431" / "Hus- og husholdningslister" / "skille.jpg",
            )
            shutil.copy2(
                self.samples / "by/05personseddel/0204_s1_no-a1450-fs10761728900001.jpg",
                mini / "1562" / "Kart" / "kart1.jpg",
            )

            jobs = discover_mini_jobs(mini)
            self.assertEqual(len(jobs), 3)
            overview = summarize_jobs(jobs)
            self.assertEqual(overview["municipalities"], 3)
            self.assertEqual(overview["by_level"]["05personseddel"], 1)
            self.assertEqual(overview["by_level"]["04husoghushald"], 1)
            self.assertEqual(overview["by_level"]["10kart"], 1)

            # Classify-only
            cls_dir = Path(tmp) / "cls_out"
            cls_summary = run_classify_only(jobs, cls_dir, workers=2)
            self.assertEqual(cls_summary["total_images"], 3)
            self.assertEqual(cls_summary["excluded"], 2)  # skilleark + kart
            self.assertEqual(cls_summary["to_transcribe"], 1)

            # Full batch med delt kø mellom 2 mål + resume
            batch_dir = Path(tmp) / "batch_out"
            targets = [
                parse_target_spec("ollama:gemma4:12b@1"),
                parse_target_spec("kix:uib/qwen4-35b@2"),
            ]

            def _fake_create(provider: str | None = None, *, model: str | None = None, **_kw):
                return _FakeLLMClient(provider or "ollama", model or "m")

            with patch("py_scripts.census1920.batch.create_client", side_effect=_fake_create):
                summary = run_batch_transcription(jobs, targets, batch_dir, classifier_mode="visual")

            self.assertEqual(summary["processed_total"], 3)
            self.assertEqual(summary["pre_excluded_visual"], 2)
            self.assertEqual(summary["status_counts"]["ok"], 1)
            self.assertEqual(summary["status_counts"]["excluded"], 2)
            self.assertTrue((batch_dir / "by_knr" / "0204" / "05personseddel.jsonl").is_file())

            # Resume skal hoppe over alle 3
            with patch("py_scripts.census1920.batch.create_client") as mock_create:
                summary2 = run_batch_transcription(jobs, targets, batch_dir, classifier_mode="visual", resume=True)
                mock_create.assert_not_called()
                self.assertEqual(summary2["newly_processed"], 0)
                self.assertEqual(summary2["processed_total"], 3)


if __name__ == "__main__":
    unittest.main()

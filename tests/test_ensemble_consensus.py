"""Einingstestar for NTNU-leverandør, samrøyst-motor (consensus) og 3-av-5 ensemble."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from py_scripts.census1920.consensus import (
    build_ensemble_consensus,
    build_image_consensus,
    normalize_for_vote,
    vote_scalar,
)
from py_scripts.census1920.ensemble import run_ensemble
from py_scripts.census1920.parallel import TranscriptionJob, parse_target_spec
from py_scripts.census1920.taxonomy import resolve_template_path
from py_scripts.census1920.templates import load_template
from py_scripts.config import find_project_root, load_settings
from py_scripts.llm import LLMClient, LLMError, create_client
from py_scripts.llm.base import ChatMessage, ChatResponse


class _StubEnsembleClient(LLMClient):
    """Stub-klient som returnerer kontrollerte verdiar og kan simulere feil på éin modell."""

    def __init__(self, provider: str, model: str, *, fail: bool = False) -> None:
        self.provider_name = provider
        self.model = model
        self.fail = fail

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        if self.fail:
            raise LLMError(f"Simulert feil på {self.model}")
        tmpl = load_template(resolve_template_path("0204", "05personseddel"))
        payload = json.loads(json.dumps(tmpl["oppslag"]["side_1"]["output_mal"]))
        payload["data"]["personseddel_nr"] = 2 if "qwen" in self.model.lower() else "2"
        payload["data"]["q1_fullt_navn"] = (
            "Herdis Moe" if "gemma" not in self.model.lower() else "Ole Lørdal"
        )
        payload["data"]["q2_kjonn"] = "K"
        payload["data"]["q3_fodselsaar"] = "1903"
        payload["data"]["q6_levevei"] = (
            "Tjenestepige" if "kimi" in self.model.lower() else "Tjenestepike"
        )
        return ChatResponse(
            text=json.dumps(payload, ensure_ascii=False),
            provider=self.provider_name,
            model=self.model,
            usage={"prompt_tokens": 100, "completion_tokens": 50},
        )


class TestNTNUProviderConfig(unittest.TestCase):
    def test_ntnu_provider_loads_key_and_inherits_kix_base_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text(
                "KIX_BASE_URL=https://models.api.uib.no/v1\nNTNU_API_KEY=ntnu-secret-key\n",
                encoding="utf-8",
            )
            cfg = load_settings(env_file=env_path, project_root=root, environ={})
            self.assertEqual(cfg.ntnu_base_url, "https://models.api.uib.no/v1")
            self.assertEqual(cfg.ntnu_api_key, "ntnu-secret-key")
            self.assertTrue(cfg.is_provider_configured("ntnu")[0])

            client = create_client(provider="ntnu", settings=cfg)
            self.assertEqual(client.provider_name, "ntnu")
            self.assertEqual(client.model, "ntnu/Qwen/Qwen3.8-27B-FP8-instant")


class TestConsensusEngine(unittest.TestCase):
    def test_normalization_unifies_bool_case_and_numbers(self) -> None:
        self.assertEqual(normalize_for_vote(True), normalize_for_vote("Ja"))
        self.assertEqual(normalize_for_vote(False), normalize_for_vote("nei."))
        self.assertEqual(normalize_for_vote(1903), normalize_for_vote("1903"))
        self.assertEqual(normalize_for_vote("  Hølen. "), normalize_for_vote("hølen"))
        self.assertIsNone(normalize_for_vote("   "))

    def test_vote_scalar_unanimous_majority_fuzzy_and_conflict(self) -> None:
        # 3/3 einig sjølv om formatet varierer
        r_un = vote_scalar([("m1", 2), ("m2", "2"), ("m3", "2")])
        self.assertEqual(r_un["status"], "unanimous")
        self.assertEqual(r_un["value"], "2")
        self.assertFalse(r_un["needs_review"])

        # 2/3 fleirtal
        r_maj = vote_scalar([("m1", "Herdis Moe"), ("m2", "Herdis Moe"), ("m3", "Ole Lørdal")])
        self.assertEqual(r_maj["status"], "majority")
        self.assertEqual(r_maj["value"], "Herdis Moe")
        self.assertFalse(r_maj["needs_review"])

        # Nær-fleirtal (fuzzy >= 0.85)
        r_fuz = vote_scalar([("m1", "Tjenestepike"), ("m2", "Tjenestepige"), ("m3", "Husarbeid")])
        self.assertEqual(r_fuz["status"], "fuzzy_majority")
        self.assertIn(r_fuz["value"], {"Tjenestepike", "Tjenestepige"})
        self.assertFalse(r_fuz["needs_review"])

        # 1/1/1 konflikt
        r_con = vote_scalar([("m1", "Hølen"), ("m2", "Kragerø"), ("m3", "Vadsø")])
        self.assertEqual(r_con["status"], "conflict")
        self.assertTrue(r_con["needs_review"])
        self.assertEqual(len(r_con["votes"]), 3)

    def test_build_image_consensus_handles_nested_dicts_and_conflicts(self) -> None:
        def _mk(model: str, name: str, city: str, fast: object) -> dict:
            return {
                "job_key": "0204/p1.jpg",
                "image": "/tmp/p1.jpg",
                "knr": "0204",
                "level": "05personseddel",
                "template_id": "05personseddel_by",
                "oppslag": "side_1",
                "target_label": model,
                "status": "ok",
                "transcription": {
                    "sidetype": "skjema",
                    "ekskluder": False,
                    "oppslag": "side_1",
                    "data": {
                        "q1_fullt_navn": name,
                        "by": city,
                        "q16a_fast_bosatt": fast,
                        "rader": [{"nr": 1, "tekst": "alpha"}],
                    },
                },
            }

        recs = [
            _mk("m1", "Herdis Moe", "Hølen", True),
            _mk("m2", "Herdis Moe", "Kragerø", "Ja"),
            _mk("m3", "Ole Nord", "Vadsø", "ja"),
        ]
        cons = build_image_consensus(recs, model_priority=["m1", "m2", "m3"])
        self.assertEqual(cons["status"], "ok")
        self.assertEqual(cons["consensus_data"]["q1_fullt_navn"], "Herdis Moe")
        self.assertIn("by", cons["conflicts"])
        self.assertNotIn("q16a_fast_bosatt", cons["conflicts"])
        self.assertTrue(cons["needs_review"])
        # m1 og m2 var enige på flest felt
        self.assertGreater(cons["model_agreement"]["m1"], cons["model_agreement"]["m3"])


class TestEnsemble3Of5(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = find_project_root()
        cls.samples = cls.root / "data" / "schema_samples"

    def test_3_of_5_ensemble_failover_consensus_and_resume(self) -> None:
        img1 = self.samples / "by/05personseddel/0204_s1_no-a1450-fs10761728900001.jpg"
        img2 = self.samples / "meta_skilleark/0431_skilleark_no-a1450-fs10171711152324.jpg"
        jobs = [
            TranscriptionJob(key="0204/personse/p1.jpg", image_path=img1, knr="0204", level="05personseddel"),
            TranscriptionJob(key="0431/hus/skille.jpg", image_path=img2, knr="0431", level="04husoghushald"),
        ]
        targets = [
            parse_target_spec("ollama:gemma4:12b@1"),
            parse_target_spec("kix:uib/glm-5.3-flash@2"),
            parse_target_spec("ntnu:ntnu/zai-org/GLM-5.3-Flash@2"),
            parse_target_spec("ntnu:ntnu/Qwen/Qwen3.8-27B-FP8-instant@2"),
            parse_target_spec("ntnu:ntnu/moonshotai/Kimi-K2.6-instant@2"),
        ]

        # Simuler at éin av dei 5 modellane feilar: dei andre 4 skal automatisk sikre 3 gyldige røyster!
        def _fake_create(provider: str | None = None, *, model: str | None = None, **_kw):
            fail = (model or "") == "ntnu/zai-org/GLM-5.3-Flash"
            return _StubEnsembleClient(provider or "kix", model or "m", fail=fail)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ens"
            with patch("py_scripts.census1920.ensemble.create_client", side_effect=_fake_create):
                res = run_ensemble(
                    jobs,
                    targets,
                    out_dir,
                    votes_needed=3,
                    classifier_mode="visual",
                    max_retries=0,
                )

            summary = res["summary"]
            self.assertEqual(summary["total_images"], 2)
            self.assertEqual(summary["ok_images"], 1)
            self.assertEqual(summary["excluded_images"], 1)
            self.assertEqual(summary["pre_excluded_visual"], 1)

            ok_item = next(c for c in res["items"] if c["status"] == "ok")
            # Skal ha fått nøyaktig 3 ulike modellar!
            self.assertEqual(ok_item["votes_used"], 3)
            self.assertEqual(len(set(ok_item["models_used"])), 3)
            self.assertEqual(ok_item["consensus_data"]["q1_fullt_navn"], "Herdis Moe")
            self.assertTrue((out_dir / "consensus.jsonl").is_file())
            self.assertTrue((out_dir / "ensemble_report.md").is_file())
            self.assertTrue((out_dir / "by_knr" / "0204" / "05personseddel.consensus.jsonl").is_file())

            # Resume skal ikkje kalle LLM på nytt når alle bilete allereie har 3 røyster / er ekskluderte
            with patch("py_scripts.census1920.ensemble.create_client") as mock_create:
                res2 = run_ensemble(
                    jobs,
                    targets,
                    out_dir,
                    votes_needed=3,
                    classifier_mode="visual",
                    resume=True,
                )
                mock_create.assert_not_called()
                self.assertEqual(res2["summary"]["ok_images"], 1)

            # Standalone build_ensemble_consensus frå votes.jsonl skal gje same resultat
            standalone = build_ensemble_consensus(
                [json.loads(ln) for ln in (out_dir / "votes.jsonl").read_text().splitlines() if ln.strip()]
            )
            self.assertEqual(standalone["summary"]["ok_images"], 1)


if __name__ == "__main__":
    unittest.main()

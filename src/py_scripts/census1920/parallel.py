"""Parallell transkribering og samanlikning på tvers av fleire LLM-modellar (t.d. Ollama + KIX).

Kvar modell køyrer i sin eigen arbeider-pool med eiga samtidigheitsgrense (t.d. 1 for lokal
Ollama-GPU og 4 for KIX-API), slik at lokal Gemma og eksterne KIX-modellar jobbar parallelt.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from py_scripts.census1920.runner import (
    VALID_CLASSIFIER_MODES,
    map_manifest_pages_to_oppslag,
    run_single_sample,
)
from py_scripts.census1920.taxonomy import normalize_knr, normalize_level
from py_scripts.census1920.visual_classifier import (
    FastVisualClassifier,
    VisualClassification,
    get_default_classifier,
)
from py_scripts.config import VALID_PROVIDERS, find_project_root
from py_scripts.llm import LLMError, create_client

DEFAULT_CONCURRENCY_BY_PROVIDER: dict[str, int] = {
    "ollama": 1,
    "kix": 4,
    "ntnu": 4,
    "google": 4,
    "antigravity": 4,
}

# Merk: KIX-modellar kan endre seg – sjekk alltid med `python -m py_scripts models --provider kix`.
# NB: uib/glm-5.3 er tekst-only; uib/glm-5.3-flash er vision-modellen.
DEFAULT_COMPARE_TARGETS: tuple[str, ...] = (
    "ollama:gemma4:12b@1",
    "kix:uib/qwen4-35b@4",
    "kix:uib/glm-5.3-flash@4",
)


def _slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_") or "item"


@dataclass(frozen=True)
class ModelTarget:
    """Ein leverandør + modell + maks samtidige kall for parallell køyring."""

    provider: str
    model: str
    concurrency: int

    @property
    def spec(self) -> str:
        return f"{self.provider}:{self.model}@{self.concurrency}"

    @property
    def label(self) -> str:
        return f"{self.provider}__{_slugify(self.model)}"


def parse_target_spec(raw: str) -> ModelTarget:
    """Pars 'provider:model[@concurrency]', t.d. 'ollama:gemma4:12b@1' eller 'kix:uib/qwen4-35b@4'."""
    cleaned = raw.strip()
    if ":" not in cleaned:
        raise ValueError(
            f"Ugyldig mål '{raw}'. Bruk formatet 'provider:model' eller 'provider:model@samtidige' "
            f"(t.d. 'ollama:gemma4:12b@1', 'kix:uib/qwen4-35b@4')."
        )
    provider, rest = cleaned.split(":", 1)
    provider = provider.strip().lower()
    if provider not in VALID_PROVIDERS:
        raise ValueError(
            f"Ukjend leverandør '{provider}' i '{raw}'. Gyldige: {', '.join(VALID_PROVIDERS)}."
        )

    concurrency = DEFAULT_CONCURRENCY_BY_PROVIDER.get(provider, 2)
    model = rest.strip()
    if "@" in model:
        model_part, conc_part = model.rsplit("@", 1)
        try:
            parsed_conc = int(conc_part.strip())
        except ValueError as exc:
            raise ValueError(
                f"Ugyldig samtidigheitstal '{conc_part}' i '{raw}' (må vere heiltal >= 1)."
            ) from exc
        if parsed_conc < 1:
            raise ValueError(f"Samtidigheit i '{raw}' må vere >= 1.")
        model = model_part.strip()
        concurrency = parsed_conc

    if not model:
        raise ValueError(f"Manglar modellnamn i '{raw}'.")

    return ModelTarget(provider=provider, model=model, concurrency=concurrency)


@dataclass(frozen=True)
class TranscriptionJob:
    """Eitt bilete som skal klassifiserast og transkriberast."""

    key: str
    image_path: Path
    knr: str
    level: str
    source_folder: str = ""
    expected_oppslag: str | None = None
    is_meta: bool = False


def load_manifest_jobs(
    manifest_path: Path,
    *,
    only: list[str] | None = None,
    limit: int | None = None,
) -> list[TranscriptionJob]:
    """Les jobbar frå data/schema_samples/manifest.json."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = manifest.get("samples") or []
    if only:
        filters = [f.lower() for f in only]
        samples = [
            s
            for s in samples
            if any(f in s["local"].lower() or f in s["level"].lower() for f in filters)
        ]
    if limit is not None:
        samples = samples[:limit]

    jobs: list[TranscriptionJob] = []
    for sample in samples:
        is_meta = sample.get("area") == "meta"
        knr = normalize_knr(sample["knr"])
        level = "05personseddel" if is_meta else normalize_level(sample["level"], knr=knr, allow_diverse=True)
        expected_oppslag = (
            None if is_meta else map_manifest_pages_to_oppslag(sample["level"], sample["pages"])
        )
        jobs.append(
            TranscriptionJob(
                key=sample["local"],
                image_path=(manifest_path.parent / sample["local"]).resolve(),
                knr=knr,
                level=level,
                source_folder=sample["level"],
                expected_oppslag=expected_oppslag,
                is_meta=is_meta,
            )
        )
    return jobs


def check_target_models(targets: list[ModelTarget]) -> dict[str, tuple[bool, str, list[str]]]:
    """Sjekk om oppgitte modellar er tilgjengelege på leverandørane før køyring."""
    available_by_provider: dict[str, list[str] | None] = {}
    errors_by_provider: dict[str, str] = {}

    for target in targets:
        if target.provider == "antigravity":
            available_by_provider["antigravity"] = [target.model]
            continue
        if target.provider in available_by_provider:
            continue
        try:
            models = create_client(provider=target.provider).list_models()
            available_by_provider[target.provider] = models
        except LLMError as exc:
            available_by_provider[target.provider] = None
            errors_by_provider[target.provider] = str(exc)

    report: dict[str, tuple[bool, str, list[str]]] = {}
    for target in targets:
        avail = available_by_provider.get(target.provider)
        if avail is None:
            report[target.spec] = (False, errors_by_provider.get(target.provider, "Utilgjengeleg"), [])
            continue
        if target.provider == "antigravity" or target.model in avail:
            report[target.spec] = (True, "OK", avail)
        else:
            report[target.spec] = (
                False,
                f"Modellen '{target.model}' finst ikkje hos {target.provider}. "
                f"Tilgjengelege: {', '.join(avail) or '(ingen)'}",
                avail,
            )
    return report


def _load_existing_jsonl(path: Path, *, retry_errors: bool = False) -> dict[str, dict[str, Any]]:
    """Last tidlegare resultat frå JSONL for resume-støtte."""
    done: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = record.get("job_key")
        if not isinstance(key, str):
            continue
        if retry_errors and record.get("status") == "error":
            continue
        done[key] = record
    return done


def _compare_data_dicts(a: dict[str, Any], b: dict[str, Any]) -> tuple[int, int, list[str]]:
    """Samanlikn to transkriberte data-objekt. Returnerer (like_felt, totalt_felt, avvikande_nøklar)."""
    keys = sorted(set(a.keys()) | set(b.keys()))
    matches = 0
    diffs: list[str] = []
    for k in keys:
        va = a.get(k)
        vb = b.get(k)
        if va == vb:
            matches += 1
        else:
            diffs.append(k)
    return matches, len(keys), diffs


def build_comparison_report(
    targets: list[ModelTarget],
    jobs: list[TranscriptionJob],
    results_by_target: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Lag strukturert samanlikningsrapport på tvers av alle køyrde modellar."""
    per_target: list[dict[str, Any]] = []
    for target in targets:
        records = list(results_by_target.get(target.label, {}).values())
        status_counts: dict[str, int] = {}
        total_elapsed = 0.0
        prompt_tokens = 0
        completion_tokens = 0
        for rec in records:
            st = str(rec.get("status") or "unknown")
            status_counts[st] = status_counts.get(st, 0) + 1
            total_elapsed += float(rec.get("elapsed_seconds") or 0.0)
            usage = rec.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens") or usage.get("promptTokenCount") or 0)
            completion_tokens += int(
                usage.get("completion_tokens") or usage.get("candidatesTokenCount") or 0
            )
        n = len(records)
        per_target.append(
            {
                "label": target.label,
                "provider": target.provider,
                "model": target.model,
                "concurrency": target.concurrency,
                "total": n,
                "ok": status_counts.get("ok", 0),
                "excluded": status_counts.get("excluded", 0),
                "prompt_bundle": status_counts.get("prompt_bundle", 0),
                "validation_error": status_counts.get("validation_error", 0),
                "error": status_counts.get("error", 0),
                "avg_seconds": round(total_elapsed / n, 2) if n else 0.0,
                "sum_seconds": round(total_elapsed, 2),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            }
        )

    # Parvis felt-samsvar mellom modellar for bilete der begge gav status='ok'
    pairwise: list[dict[str, Any]] = []
    for i in range(len(targets)):
        for j in range(i + 1, len(targets)):
            ta, tb = targets[i], targets[j]
            ra_map = results_by_target.get(ta.label, {})
            rb_map = results_by_target.get(tb.label, {})
            shared_images = 0
            matched_fields = 0
            total_fields = 0
            per_image_diffs: list[dict[str, Any]] = []
            for job in jobs:
                ra = ra_map.get(job.key)
                rb = rb_map.get(job.key)
                if not ra or not rb:
                    continue
                if ra.get("status") != "ok" or rb.get("status") != "ok":
                    continue
                da = (ra.get("transcription") or {}).get("data")
                db = (rb.get("transcription") or {}).get("data")
                if not isinstance(da, dict) or not isinstance(db, dict):
                    continue
                shared_images += 1
                m, tot, diffs = _compare_data_dicts(da, db)
                matched_fields += m
                total_fields += tot
                if diffs:
                    per_image_diffs.append(
                        {
                            "job_key": job.key,
                            "agreement": round(m / tot, 3) if tot else 1.0,
                            "diff_fields": diffs[:12],
                        }
                    )
            pairwise.append(
                {
                    "model_a": f"{ta.provider}:{ta.model}",
                    "model_b": f"{tb.provider}:{tb.model}",
                    "shared_ok_images": shared_images,
                    "field_agreement": round(matched_fields / total_fields, 4) if total_fields else None,
                    "matched_fields": matched_fields,
                    "total_fields": total_fields,
                    "image_diffs": per_image_diffs,
                }
            )

    return {
        "total_jobs": len(jobs),
        "targets": per_target,
        "pairwise_agreement": pairwise,
    }


def render_comparison_markdown(report: dict[str, Any]) -> str:
    """Lag ei leseleg Markdown-oppsummering av parallell modellkøyring."""
    lines = [
        "# Modellsamanlikning – Folketellinga 1920",
        "",
        f"Totalt antal bilete i køyringa: **{report['total_jobs']}**",
        "",
        "## Oppsummering per modell",
        "",
        "| Modell | Samtidige | OK | Ekskludert | Valideringsfeil | Feil | Snitt (s) | Tokens (inn/ut) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["targets"]:
        lines.append(
            f"| `{row['provider']}:{row['model']}` | {row['concurrency']} | {row['ok']} | "
            f"{row['excluded']} | {row['validation_error']} | {row['error']} | "
            f"{row['avg_seconds']:.2f} | {row['prompt_tokens']}/{row['completion_tokens']} |"
        )

    if report.get("pairwise_agreement"):
        lines.extend(["", "## Parvis felt-samsvar (status = ok)", ""])
        lines.append("| Modell A | Modell B | Felles OK | Felt-samsvar |")
        lines.append("|---|---|---:|---:|")
        for pair in report["pairwise_agreement"]:
            agr = (
                f"{pair['field_agreement'] * 100:.1f}% ({pair['matched_fields']}/{pair['total_fields']})"
                if pair["field_agreement"] is not None
                else "—"
            )
            lines.append(
                f"| `{pair['model_a']}` | `{pair['model_b']}` | {pair['shared_ok_images']} | {agr} |"
            )

    return "\n".join(lines) + "\n"


def run_parallel_comparison(
    jobs: list[TranscriptionJob],
    targets: list[ModelTarget],
    out_dir: Path,
    *,
    classifier_mode: str = "hybrid",
    resume: bool = True,
    retry_errors: bool = False,
    visual_classifier: FastVisualClassifier | None = None,
    templates_dir: Path | None = None,
) -> dict[str, Any]:
    """Køyr alle oppgitte modellar parallelt på same biletesett og lagre samanlikning."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    # Steg 1: Felles rask visuell forhåndsklassifisering (éin gong per bilete på CPU)
    preclassified_map: dict[str, VisualClassification] = {}
    if classifier_mode in {"visual", "hybrid"}:
        vclf = visual_classifier or get_default_classifier()
        t_cls = time.monotonic()
        for job in jobs:
            preclassified_map[job.key] = vclf.classify(
                job.image_path,
                knr=job.knr,
                expected_level=job.level,
            )
        cls_elapsed = time.monotonic() - t_cls
        print(
            f"Visuell forhåndsklassifisering: {len(jobs)} bilete på {cls_elapsed:.2f}s",
            flush=True,
        )

    print_lock = threading.Lock()
    results_by_target: dict[str, dict[str, dict[str, Any]]] = {}

    def _run_target(target: ModelTarget) -> tuple[str, dict[str, dict[str, Any]]]:
        target_dir = out_dir / target.label
        target_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = target_dir / "results.jsonl"

        existing = (
            _load_existing_jsonl(jsonl_path, retry_errors=retry_errors)
            if resume
            else {}
        )
        if not resume and jsonl_path.exists():
            jsonl_path.unlink()

        target_results = dict(existing)
        pending_jobs = [j for j in jobs if j.key not in existing]

        if existing:
            with print_lock:
                print(
                    f"[{target.label}] Resume: hoppar over {len(existing)} ferdige, køyrer {len(pending_jobs)} att.",
                    flush=True,
                )

        write_lock = threading.Lock()

        def _process_one(job: TranscriptionJob) -> dict[str, Any]:
            client = create_client(provider=target.provider, model=target.model)
            try:
                res = run_single_sample(
                    image_path=job.image_path,
                    knr=job.knr,
                    level=job.level,
                    provider=target.provider,
                    model=target.model,
                    oppslag_override=job.expected_oppslag if classifier_mode == "none" else None,
                    classifier_mode=classifier_mode,
                    preclassified=preclassified_map.get(job.key),
                    client=client,
                    templates_dir=templates_dir,
                )
            except Exception as exc:
                res = {
                    "image": str(job.image_path),
                    "knr": job.knr,
                    "level": job.level,
                    "provider": target.provider,
                    "model": target.model,
                    "status": "error",
                    "error": str(exc),
                    "elapsed_seconds": 0.0,
                }
            res["job_key"] = job.key
            res["target_label"] = target.label
            return res

        with ThreadPoolExecutor(max_workers=target.concurrency) as pool:
            futures = {pool.submit(_process_one, job): job for job in pending_jobs}
            completed_count = len(existing)
            total_count = len(jobs)
            for fut in as_completed(futures):
                job = futures[fut]
                rec = fut.result()
                completed_count += 1
                with write_lock:
                    target_results[job.key] = rec
                    with jsonl_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    item_file = target_dir / f"{_slugify(job.key)}.json"
                    item_file.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
                with print_lock:
                    st = rec.get("status", "?")
                    el = rec.get("elapsed_seconds", 0.0)
                    opp = rec.get("oppslag") or "-"
                    print(
                        f"[{target.label}] ({completed_count}/{total_count}) "
                        f"{st:<10} {job.key} (oppslag={opp}, {el}s)",
                        flush=True,
                    )

        return target.label, target_results

    # Steg 2: Køyr alle mål parallelt
    with ThreadPoolExecutor(max_workers=max(1, len(targets))) as outer_pool:
        outer_futs = [outer_pool.submit(_run_target, t) for t in targets]
        for fut in as_completed(outer_futs):
            label, res_map = fut.result()
            results_by_target[label] = res_map

    report = build_comparison_report(targets, jobs, results_by_target)
    report["wall_clock_seconds"] = round(time.monotonic() - t_start, 2)

    (out_dir / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "comparison.md").write_text(
        render_comparison_markdown(report), encoding="utf-8"
    )
    return report


def add_compare_arguments(parser: argparse.ArgumentParser) -> None:
    """Legg til CLI-argument for parallell modellsamanlikning."""
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        help=(
            "Modellmål på forma 'provider:model[@samtidige]'. Kan gjentakast. "
            "Døme: --target ollama:gemma4:12b@1 --target kix:uib/qwen4-35b@4 --target kix:uib/glm-5.3@4"
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Bruk manifest.json som biletekjelde (standard når --input-dir ikkje er oppgitt).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Alternativ kjelde: køyr på bilete frå ei mappe i /scan2/cens/daimg/1920/mini.",
    )
    parser.add_argument("--knr", nargs="*", default=None, help="Filtrer på kommunenummer (med --input-dir).")
    parser.add_argument("--level", nargs="*", default=None, help="Filtrer på nivåkode (med --input-dir).")
    parser.add_argument("--only", nargs="*", default=None, help="Filtrer manifest-bilete på delstreng.")
    parser.add_argument("--limit", type=int, default=None, help="Maks antal bilete å samanlikne.")
    parser.add_argument(
        "--classifier",
        choices=VALID_CLASSIFIER_MODES,
        default="hybrid",
        help="Klassifiseringsmodus før transkribering (standard: hybrid).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Målmappe for resultat og samanlikningsrapport (standard: data/test_runs/compare).",
    )
    parser.add_argument("--no-resume", action="store_true", help="Køyr alle bilete på nytt.")
    parser.add_argument("--retry-errors", action="store_true", help="Køyr feila bilete på nytt ved resume.")
    parser.add_argument("--no-check-models", action="store_true", help="Hopp over forhåndssjekk av modellnamn.")
    parser.add_argument(
        "--skip-missing-models",
        action="store_true",
        help="Fortset med tilgjengelege mål dersom ein modell manglar hos leverandøren.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Vis plan og tilgjengelege modellar utan å køyre.")


def cmd_compare(args: argparse.Namespace) -> int:
    from py_scripts.census1920.batch import discover_mini_jobs

    root = find_project_root()
    raw_targets = args.target or list(DEFAULT_COMPARE_TARGETS)
    targets = [parse_target_spec(spec) for spec in raw_targets]

    if args.input_dir is not None:
        jobs = discover_mini_jobs(
            args.input_dir,
            knrs=args.knr,
            levels=args.level,
            limit=args.limit,
        )
    else:
        manifest_path = args.manifest or (root / "data" / "schema_samples" / "manifest.json")
        jobs = load_manifest_jobs(manifest_path, only=args.only, limit=args.limit)

    if not jobs:
        print("Ingen bilete å køyre etter filtrering.", file=sys.stderr)
        return 1

    if not args.no_check_models:
        checks = check_target_models(targets)
        active_targets: list[ModelTarget] = []
        missing = False
        for target in targets:
            ok, msg, _avail = checks[target.spec]
            if ok:
                print(f"[KLAR] {target.spec}")
                active_targets.append(target)
            else:
                missing = True
                print(f"[FEIL] {target.spec}: {msg}", file=sys.stderr)
        if missing and not args.skip_missing_models:
            print(
                "Avbryt fordi ein eller fleire modellar manglar. "
                "Bruk --skip-missing-models eller juster --target.",
                file=sys.stderr,
            )
            return 2
        targets = active_targets
        if not targets:
            print("Ingen tilgjengelege modellmål att.", file=sys.stderr)
            return 2

    out_dir = args.out_dir or (root / "data" / "test_runs" / "compare")

    if args.dry_run:
        print(f"\n[DRY-RUN] {len(jobs)} bilete mot {len(targets)} mål parallelt -> {out_dir}")
        for t in targets:
            print(f"  - {t.spec} (ut-mappe: {out_dir / t.label})")
        for j in jobs[:10]:
            print(f"  * {j.key} (knr={j.knr}, level={j.level})")
        if len(jobs) > 10:
            print(f"  ... og {len(jobs) - 10} fleire bilete")
        return 0

    report = run_parallel_comparison(
        jobs,
        targets,
        out_dir,
        classifier_mode=args.classifier,
        resume=not args.no_resume,
        retry_errors=args.retry_errors,
    )
    print("\n" + render_comparison_markdown(report))
    print(f"Lagra rapport: {out_dir / 'comparison.md'} ({report['wall_clock_seconds']}s veggklokketid)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="census1920-compare",
        description="Køyr og samanlikn fleire LLM-modellar parallelt (t.d. lokal Ollama Gemma + KIX).",
    )
    add_compare_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return cmd_compare(args)
    except (LLMError, FileNotFoundError, ValueError) as exc:
        print(f"Feil: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

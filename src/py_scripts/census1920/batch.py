"""Skalerbar batch-pipeline for klassifisering og transkribering av /scan2/cens/daimg/1920/mini.

Støttar:
- Automatisk oppdaging av <root>/<knr>/<mappenamn>/*.jpg med nivå-normalisering frå taxonomy.py
- Tørrkøyring (--dry-run) og rask CPU-klassifisering utan LLM (--classify-only)
- Deling av éin felles jobbkø på tvers av fleire modellar/leverandørar parallelt
  (t.d. --target ollama:gemma4:12b@1 --target kix:uib/qwen4-35b@4)
- Checkpoint/resume via JSONL (både samla results.jsonl og per-kommune by_knr/<knr>/<level>.jsonl)
"""

from __future__ import annotations

import argparse
import json
import queue
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from py_scripts.census1920.parallel import (
    DEFAULT_CONCURRENCY_BY_PROVIDER,
    ModelTarget,
    TranscriptionJob,
    _load_existing_jsonl,
    check_target_models,
    parse_target_spec,
)
from py_scripts.census1920.runner import VALID_CLASSIFIER_MODES, run_single_sample
from py_scripts.census1920.sequence import (
    save_sequence_outputs,
    validate_classification_records,
)
from py_scripts.census1920.taxonomy import normalize_knr, normalize_level
from py_scripts.census1920.visual_classifier import (
    FastVisualClassifier,
    VisualClassification,
    get_default_classifier,
)
from py_scripts.config import VALID_PROVIDERS, find_project_root, load_settings
from py_scripts.llm import LLMError, create_client

DEFAULT_MINI_ROOT = Path("/scan2/cens/daimg/1920/mini")
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})
_KNR_DIR_RE = re.compile(r"^\d{1,4}$")


def discover_mini_jobs(
    root_dir: Path,
    *,
    knrs: list[str] | None = None,
    levels: list[str] | None = None,
    exclude_levels: list[str] | None = None,
    limit: int | None = None,
    limit_per_folder: int | None = None,
) -> list[TranscriptionJob]:
    """Oppdag alle biletfiler under <root>/<knr>/<nivåmappe>/ (eller <root_knr>/<nivåmappe>/)."""
    root = root_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Fann ikkje datamappa: {root}")

    knr_filter = {normalize_knr(k) for k in knrs} if knrs else None
    level_filter = (
        {normalize_level(lv, allow_diverse=True) for lv in levels} if levels else None
    )
    exclude_filter = (
        {normalize_level(lv, allow_diverse=True) for lv in exclude_levels}
        if exclude_levels
        else set()
    )

    # Støtt både heile mini-rota (med kommunemapper under) og éi enkelt kommunemappe
    if _KNR_DIR_RE.match(root.name):
        knr_dirs = [root]
    else:
        knr_dirs = sorted(
            p for p in root.iterdir() if p.is_dir() and _KNR_DIR_RE.match(p.name)
        )

    jobs: list[TranscriptionJob] = []
    for knr_dir in knr_dirs:
        knr = normalize_knr(knr_dir.name)
        if knr_filter and knr not in knr_filter:
            continue

        for level_dir in sorted(p for p in knr_dir.iterdir() if p.is_dir()):
            norm_level = normalize_level(level_dir.name, knr=knr, allow_diverse=True)
            if level_filter and norm_level not in level_filter:
                continue
            if norm_level in exclude_filter:
                continue

            files = sorted(
                f
                for f in level_dir.rglob("*")
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            )
            if limit_per_folder is not None:
                files = files[:limit_per_folder]

            for img_path in files:
                rel_in_level = img_path.relative_to(level_dir).as_posix()
                job_key = f"{knr}/{level_dir.name}/{rel_in_level}"
                jobs.append(
                    TranscriptionJob(
                        key=job_key,
                        image_path=img_path,
                        knr=knr,
                        level=norm_level,
                        source_folder=level_dir.name,
                    )
                )
                if limit is not None and len(jobs) >= limit:
                    return jobs

    return jobs


def summarize_jobs(jobs: list[TranscriptionJob]) -> dict[str, Any]:
    """Lag oversikt over kommunar og normaliserte nivå i oppdaga jobbar."""
    by_knr: dict[str, dict[str, int]] = {}
    by_level: dict[str, int] = {}
    for job in jobs:
        by_knr.setdefault(job.knr, {})
        by_knr[job.knr][job.level] = by_knr[job.knr].get(job.level, 0) + 1
        by_level[job.level] = by_level.get(job.level, 0) + 1
    return {
        "total_images": len(jobs),
        "municipalities": len(by_knr),
        "by_level": dict(sorted(by_level.items())),
        "by_knr": {k: dict(sorted(v.items())) for k, v in sorted(by_knr.items())},
    }


def run_classify_only(
    jobs: list[TranscriptionJob],
    out_dir: Path,
    *,
    workers: int = 4,
    visual_classifier: FastVisualClassifier | None = None,
) -> dict[str, Any]:
    """Køyr berre den raske CPU-klassifikatoren på alle jobbar og lagre manifest + oppsummering."""
    out_dir.mkdir(parents=True, exist_ok=True)
    vclf = visual_classifier or get_default_classifier()
    manifest_path = out_dir / "classification_manifest.jsonl"
    t0 = time.monotonic()

    counts_sidetype: dict[str, int] = {}
    counts_template_oppslag: dict[str, int] = {}
    excluded_count = 0
    needs_review_count = 0
    q17_counts = {"true": 0, "false": 0}
    records: list[dict[str, Any]] = []

    def _classify_one(job: TranscriptionJob) -> dict[str, Any]:
        res = vclf.classify(job.image_path, knr=job.knr, expected_level=job.level)
        return {
            "job_key": job.key,
            "image": str(job.image_path),
            "knr": job.knr,
            "level": job.level,
            "source_folder": job.source_folder,
            **res.to_dict(),
        }

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_classify_one, job) for job in jobs]
        done = 0
        for fut in as_completed(futs):
            rec = fut.result()
            records.append(rec)
            done += 1
            st = rec["sidetype"]
            counts_sidetype[st] = counts_sidetype.get(st, 0) + 1
            if rec["ekskluder"]:
                excluded_count += 1
            else:
                key = f"{rec['template_id']}:{rec['oppslag']}"
                counts_template_oppslag[key] = counts_template_oppslag.get(key, 0) + 1
            if rec["needs_review"]:
                needs_review_count += 1
            if rec["har_17ab"] is True:
                q17_counts["true"] += 1
            elif rec["har_17ab"] is False:
                q17_counts["false"] += 1
            if done % 1000 == 0 or done == len(jobs):
                elapsed = time.monotonic() - t0
                rate = done / max(elapsed, 1e-6)
                print(
                    f"[KLASSIFISERING] {done}/{len(jobs)} ({rate:.1f} bilete/s, ekskludert={excluded_count}, review={needs_review_count})",
                    flush=True,
                )

    records.sort(key=lambda r: r["job_key"])
    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    seq_report = validate_classification_records(records)
    save_sequence_outputs(seq_report, out_dir)

    elapsed = round(time.monotonic() - t0, 2)
    summary = {
        "total_images": len(jobs),
        "to_transcribe": len(jobs) - excluded_count,
        "excluded": excluded_count,
        "needs_review": needs_review_count,
        "sidetype_counts": dict(sorted(counts_sidetype.items())),
        "template_oppslag_counts": dict(sorted(counts_template_oppslag.items())),
        "har_17ab_counts": q17_counts,
        "sequence_check": {
            "paired_folders_checked": seq_report["paired_folders_checked"],
            "total_pairs": seq_report["total_pairs"],
            "clean_pairs": seq_report["clean_pairs"],
            "odd_folders": seq_report["odd_folders"],
            "total_hard_anomalies": seq_report["total_hard_anomalies"],
            "hard_anomaly_types": seq_report["hard_anomaly_types"],
            "soft_warning_counts": seq_report["soft_warning_counts"],
            "urn_diff_hist": seq_report["urn_diff_hist"],
            "report_md": str(out_dir / "sequence_report.md"),
            "pairs_jsonl": str(out_dir / "pairs.jsonl"),
        },
        "elapsed_seconds": elapsed,
        "images_per_second": round(len(jobs) / max(elapsed, 1e-6), 1),
        "manifest_path": str(manifest_path),
    }
    (out_dir / "classification_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def run_batch_transcription(
    jobs: list[TranscriptionJob],
    targets: list[ModelTarget],
    out_dir: Path,
    *,
    classifier_mode: str = "hybrid",
    resume: bool = True,
    retry_errors: bool = False,
    max_retries: int = 1,
    classify_workers: int = 4,
    visual_classifier: FastVisualClassifier | None = None,
    templates_dir: Path | None = None,
) -> dict[str, Any]:
    """Køyr batch-transkribering over alle jobbar med checkpoint/resume og felles arbeidskø."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = out_dir / "results.jsonl"
    by_knr_dir = out_dir / "by_knr"
    t_start = time.monotonic()

    existing = _load_existing_jsonl(results_jsonl, retry_errors=retry_errors) if resume else {}
    if not resume and results_jsonl.exists():
        results_jsonl.unlink()

    pending = [j for j in jobs if j.key not in existing]
    if existing:
        print(
            f"[BATCH] Resume: {len(existing)} ferdige hoppa over, {len(pending)} gjenstår av {len(jobs)}.",
            flush=True,
        )

    write_lock = threading.Lock()
    print_lock = threading.Lock()
    all_records: dict[str, dict[str, Any]] = dict(existing)

    def _record_result(job: TranscriptionJob, rec: dict[str, Any]) -> None:
        rec["job_key"] = job.key
        rec["source_folder"] = job.source_folder
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        knr_file = by_knr_dir / job.knr / f"{job.level}.jsonl"
        with write_lock:
            all_records[job.key] = rec
            with results_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
            knr_file.parent.mkdir(parents=True, exist_ok=True)
            with knr_file.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()

    # Steg 1: Rask visuell forhåndsklassifisering på CPU for å luke vekk blanke/skilleark/kart før LLM-kø
    preclassified_map: dict[str, VisualClassification] = {}
    llm_queue_jobs: list[TranscriptionJob] = []
    pre_excluded = 0

    if classifier_mode in {"visual", "hybrid"} and pending:
        vclf = visual_classifier or get_default_classifier()
        t_cls = time.monotonic()

        def _precls(job: TranscriptionJob) -> tuple[TranscriptionJob, VisualClassification]:
            return job, vclf.classify(job.image_path, knr=job.knr, expected_level=job.level)

        with ThreadPoolExecutor(max_workers=max(1, classify_workers)) as pool:
            for job, vres in pool.map(lambda j: _precls(j), pending):
                preclassified_map[job.key] = vres
                if vres.ekskluder and (classifier_mode == "visual" or not vres.needs_review):
                    rec = {
                        "image": str(job.image_path),
                        "knr": job.knr,
                        "level": job.level,
                        "provider": "visual_prefilter",
                        "model": "fast-visual-v1",
                        "classifier_mode": classifier_mode,
                        "classifier_used": "visual",
                        "status": "excluded",
                        "classification": vres.to_dict(),
                        "transcription": {
                            "sidetype": vres.sidetype,
                            "ekskluder": True,
                            "oppslag": None,
                            "data": None,
                            "merknader": vres.reason,
                        },
                        "validation_errors": [],
                        "elapsed_seconds": 0.0,
                    }
                    _record_result(job, rec)
                    pre_excluded += 1
                else:
                    llm_queue_jobs.append(job)

        print(
            f"[BATCH] Visuell forhåndssjekk ferdig på {time.monotonic() - t_cls:.2f}s: "
            f"{pre_excluded} ekskludert utan LLM, {len(llm_queue_jobs)} sendt til transkriberingskø.",
            flush=True,
        )
    else:
        llm_queue_jobs = list(pending)

    # Steg 2: Felles arbeidskø som alle mål/arbeidarar tømmer parallelt
    work_q: queue.Queue[TranscriptionJob | None] = queue.Queue()
    for job in llm_queue_jobs:
        work_q.put(job)

    total_llm_jobs = len(llm_queue_jobs)
    done_counter = {"n": 0}

    def _worker_loop(target: ModelTarget, worker_idx: int) -> None:
        client = create_client(provider=target.provider, model=target.model)
        while True:
            try:
                job = work_q.get_nowait()
            except queue.Empty:
                return
            if job is None:
                return

            last_exc: Exception | None = None
            rec: dict[str, Any] | None = None
            for attempt in range(max_retries + 1):
                try:
                    rec = run_single_sample(
                        image_path=job.image_path,
                        knr=job.knr,
                        level=job.level,
                        provider=target.provider,
                        model=target.model,
                        classifier_mode=classifier_mode,
                        preclassified=preclassified_map.get(job.key),
                        client=client,
                        templates_dir=templates_dir,
                    )
                    break
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc)
                    # Ikkje prøv på nytt ved permanente HTTP-feil som 401/402/404
                    if any(code in msg for code in ("HTTP 401", "HTTP 402", "HTTP 404")):
                        break
                    if attempt < max_retries:
                        time.sleep(1.5 * (attempt + 1))

            if rec is None:
                rec = {
                    "image": str(job.image_path),
                    "knr": job.knr,
                    "level": job.level,
                    "provider": target.provider,
                    "model": target.model,
                    "classifier_mode": classifier_mode,
                    "status": "error",
                    "error": str(last_exc),
                    "elapsed_seconds": 0.0,
                }

            rec["target_label"] = target.label
            _record_result(job, rec)

            with print_lock:
                done_counter["n"] += 1
                n_done = done_counter["n"]
                st = rec.get("status", "?")
                el = rec.get("elapsed_seconds", 0.0)
                opp = rec.get("oppslag") or "-"
                print(
                    f"[BATCH {n_done}/{total_llm_jobs}] [{target.label}#{worker_idx}] "
                    f"{st:<10} {job.key} (oppslag={opp}, {el}s)",
                    flush=True,
                )

    threads: list[threading.Thread] = []
    if total_llm_jobs > 0:
        for target in targets:
            for idx in range(1, target.concurrency + 1):
                t = threading.Thread(
                    target=_worker_loop,
                    args=(target, idx),
                    name=f"{target.label}-{idx}",
                    daemon=True,
                )
                t.start()
                threads.append(t)
        for t in threads:
            t.join()

    # Steg 3: Lag samandrag
    wall_seconds = round(time.monotonic() - t_start, 2)
    status_counts: dict[str, int] = {}
    by_provider_model: dict[str, int] = {}
    by_knr_status: dict[str, dict[str, int]] = {}
    for rec in all_records.values():
        st = str(rec.get("status") or "unknown")
        status_counts[st] = status_counts.get(st, 0) + 1
        pm = f"{rec.get('provider', '?')}:{rec.get('model', '?')}"
        by_provider_model[pm] = by_provider_model.get(pm, 0) + 1
        knr = str(rec.get("knr") or "????")
        by_knr_status.setdefault(knr, {})
        by_knr_status[knr][st] = by_knr_status[knr].get(st, 0) + 1

    summary = {
        "total_jobs": len(jobs),
        "processed_total": len(all_records),
        "newly_processed": len(pending),
        "pre_excluded_visual": pre_excluded,
        "targets": [t.spec for t in targets],
        "classifier_mode": classifier_mode,
        "status_counts": dict(sorted(status_counts.items())),
        "by_provider_model": dict(sorted(by_provider_model.items())),
        "by_knr": {k: dict(sorted(v.items())) for k, v in sorted(by_knr_status.items())},
        "wall_clock_seconds": wall_seconds,
        "images_per_minute": round((len(pending) / max(wall_seconds, 1e-6)) * 60.0, 1),
        "results_jsonl": str(results_jsonl),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def add_batch_arguments(parser: argparse.ArgumentParser) -> None:
    """Legg til CLI-argument for batch-køyring mot /scan2/cens/daimg/1920/mini."""
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_MINI_ROOT,
        help=f"Rotmappe med <knr>/<nivå>/*.jpg (standard: {DEFAULT_MINI_ROOT}).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Målmappe for JSONL-resultat og oppsummering (standard: data/batch_runs/<tidsstempel>).",
    )
    parser.add_argument("--knr", nargs="*", default=None, help="Filtrer på eitt eller fleire kommunenummer.")
    parser.add_argument(
        "--level",
        nargs="*",
        default=None,
        help="Filtrer på normalisert nivåkode (t.d. 01hovedliste 02kretsliste 05personseddel).",
    )
    parser.add_argument(
        "--exclude-level",
        nargs="*",
        default=None,
        help="Hopp over oppgitte nivå (t.d. 10kart 09sammendrag).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Maks antal bilete totalt.")
    parser.add_argument(
        "--limit-per-folder",
        type=int,
        default=None,
        help="Maks antal bilete per kommunemappe/nivå (nyttig for stratifisert prøvekøyring).",
    )
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        help=(
            "Eitt eller fleire mål som deler på arbeidskøa parallelt, t.d. "
            "--target ollama:gemma4:12b@1 --target kix:uib/qwen4-35b@4"
        ),
    )
    parser.add_argument("--provider", choices=VALID_PROVIDERS, default=None, help="Enkeltleverandør (om --target ikkje er oppgitt).")
    parser.add_argument("--model", default=None, help="Modell for --provider.")
    parser.add_argument("--workers", type=int, default=None, help="Antal samtidige kall for --provider.")
    parser.add_argument(
        "--classifier",
        choices=VALID_CLASSIFIER_MODES,
        default="hybrid",
        help="Klassifiseringsmodus (standard: hybrid = visuell CPU + LLM-fallback ved uvisse).",
    )
    parser.add_argument("--classify-workers", type=int, default=4, help="CPU-trådar for visuell forhåndsklassifisering.")
    parser.add_argument("--classify-only", action="store_true", help="Køyr berre rask CPU-klassifisering utan LLM.")
    parser.add_argument("--dry-run", action="store_true", help="Vis oversikt over oppdaga kommunar og bilete utan å køyre.")
    parser.add_argument("--no-resume", action="store_true", help="Køyr alt på nytt i staden for å halde fram frå results.jsonl.")
    parser.add_argument("--retry-errors", action="store_true", help="Prøv tidlegare feila bilete på nytt ved resume.")
    parser.add_argument("--max-retries", type=int, default=1, help="Antal gjenforsøk ved mellombelse nettverksfeil.")
    parser.add_argument("--no-check-models", action="store_true", help="Hopp over forhåndssjekk av modellnamn.")


def _resolve_batch_targets(args: argparse.Namespace) -> list[ModelTarget]:
    if args.target:
        return [parse_target_spec(spec) for spec in args.target]
    settings = load_settings()
    provider = (args.provider or settings.default_provider).lower()
    if args.model:
        model = args.model
    elif provider == "kix":
        model = settings.kix_model
    elif provider == "ntnu":
        model = settings.ntnu_model
    elif provider == "google":
        model = settings.google_model
    elif provider == "ollama":
        model = settings.ollama_model
    else:
        model = "antigravity-local"
    conc = args.workers or DEFAULT_CONCURRENCY_BY_PROVIDER.get(provider, 2)
    return [ModelTarget(provider=provider, model=model, concurrency=max(1, conc))]


def cmd_batch(args: argparse.Namespace) -> int:
    root = find_project_root()
    jobs = discover_mini_jobs(
        args.root,
        knrs=args.knr,
        levels=args.level,
        exclude_levels=args.exclude_level,
        limit=args.limit,
        limit_per_folder=args.limit_per_folder,
    )
    if not jobs:
        print(f"Ingen bilete funne i {args.root} med valde filter.", file=sys.stderr)
        return 1

    overview = summarize_jobs(jobs)

    if args.dry_run:
        print(f"[DRY-RUN] Oppdaga {overview['total_images']} bilete i {overview['municipalities']} kommunar ({args.root}):")
        print("\nPer nivå:")
        for lvl, cnt in overview["by_level"].items():
            print(f"  - {lvl:<22} {cnt:>6}")
        print("\nPer kommune:")
        for knr, lvls in overview["by_knr"].items():
            parts = ", ".join(f"{lv}={c}" for lv, c in lvls.items())
            print(f"  - {knr}: {parts}")
        return 0

    out_dir = args.out_dir or (root / "data" / "batch_runs" / time.strftime("%Y%m%d_%H%M%S"))

    if args.classify_only:
        summary = run_classify_only(jobs, out_dir, workers=args.classify_workers)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    targets = _resolve_batch_targets(args)
    if not args.no_check_models:
        checks = check_target_models(targets)
        for t in targets:
            ok, msg, _avail = checks[t.spec]
            if not ok:
                print(f"[FEIL] {t.spec}: {msg}", file=sys.stderr)
                return 2
            print(f"[KLAR] {t.spec}")

    summary = run_batch_transcription(
        jobs,
        targets,
        out_dir,
        classifier_mode=args.classifier,
        resume=not args.no_resume,
        retry_errors=args.retry_errors,
        max_retries=args.max_retries,
        classify_workers=args.classify_workers,
    )
    print("\nBatch-oppsummering:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="census1920-batch",
        description="Batch-klassifisering og transkribering for /scan2/cens/daimg/1920/mini.",
    )
    add_batch_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return cmd_batch(args)
    except (LLMError, FileNotFoundError, ValueError) as exc:
        print(f"Feil: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

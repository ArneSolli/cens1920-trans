"""3-av-5 (K-av-M) parallell ensemble-køyring med automatisk samrøyst (consensus).

Alle modellane i poolen (t.d. 5 modellar fordelt på lokal Ollama, KIX UiB og KIX NTNU) jobbar
parallelt med eiga samtidigheitsgrense, medan kvar side får nøyaktig `votes` (standard 3) ulike
modellar. Dersom ein modell feilar på ei side, tek ein av dei andre modellane over automatisk.
Når køyringa er ferdig, blir felt-for-felt samrøyst og review_queue.jsonl bygde automatisk.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from py_scripts.census1920.batch import DEFAULT_MINI_ROOT, discover_mini_jobs, summarize_jobs
from py_scripts.census1920.consensus import (
    build_ensemble_consensus,
    render_consensus_markdown,
)
from py_scripts.census1920.parallel import (
    ModelTarget,
    TranscriptionJob,
    check_target_models,
    load_manifest_jobs,
    parse_target_spec,
)
from py_scripts.census1920.runner import VALID_CLASSIFIER_MODES, run_single_sample
from py_scripts.census1920.visual_classifier import (
    FastVisualClassifier,
    VisualClassification,
    get_default_classifier,
)
from py_scripts.config import find_project_root
from py_scripts.llm import LLMError, create_client

# Standard 5-modell-pool (sortert med sterkaste vision-modellar først for tie-breaking).
# NTNU_API_KEY har maks 10 samtidige kall totalt -> 4 + 3 + 2 = 9 (trygt under grensa).
DEFAULT_ENSEMBLE_TARGETS: tuple[str, ...] = (
    "kix:uib/glm-5.3-flash@6",
    "ntnu:ntnu/Qwen/Qwen3.8-27B-FP8-instant@4",
    "ntnu:ntnu/moonshotai/Kimi-K2.6-instant@3",
    "ntnu:ntnu/zai-org/GLM-5.3-Flash@2",
    "ollama:gemma4:12b@1",
)

# Maks samtidige kall per API-nøkkel/leverandør (hindrar HTTP 429 max_parallel_requests)
PROVIDER_MAX_INFLIGHT: dict[str, int] = {
    "ntnu": 9,
    "kix": 9,
}


def _short_error_tag(error_text: str) -> str:
    """Trekk ut ein kort feil-etikett for ryddig terminallogging."""
    text = error_text.strip()
    for code in ("HTTP 429", "HTTP 401", "HTTP 402", "HTTP 403", "HTTP 404", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504"):
        if code in text:
            return code
    if "timed out" in text.lower() or "timeout" in text.lower():
        return "timeout"
    if "RemoteDisconnected" in text:
        return "RemoteDisconnected"
    first = text.splitlines()[0] if text else "ukjend feil"
    return first[:60] + ("..." if len(first) > 60 else "")


def _model_family(target: ModelTarget) -> str:
    """Enkel familienøkkel for å spreie røyster over ulike modellfamiliar når mogleg."""
    low = target.model.lower()
    for fam in ("glm", "qwen", "kimi", "gemma", "borealis", "mistral", "deepseek", "gpt"):
        if fam in low:
            return fam
    return target.label


def _load_existing_votes(
    votes_jsonl: Path,
    *,
    retry_errors: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, set[str]], dict[str, set[str]], set[str]]:
    """Last tidlegare røyster frå votes.jsonl for resume.

    Returnerer (alle_røyster, ok_per_job, failed_per_job, ekskluderte_jobbar).
    """
    records: list[dict[str, Any]] = []
    ok_per_job: dict[str, set[str]] = {}
    failed_per_job: dict[str, set[str]] = {}
    excluded_jobs: set[str] = set()

    if not votes_jsonl.is_file():
        return records, ok_per_job, failed_per_job, excluded_jobs

    for line in votes_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = rec.get("job_key")
        if not isinstance(key, str):
            continue
        st = rec.get("status")
        tlabel = str(rec.get("target_label") or f"{rec.get('provider', '?')}:{rec.get('model', '?')}")

        if retry_errors and st == "error":
            continue

        records.append(rec)
        if st == "excluded" and rec.get("provider") == "visual_prefilter":
            excluded_jobs.add(key)
        elif st == "ok":
            ok_per_job.setdefault(key, set()).add(tlabel)
        elif st == "excluded":
            ok_per_job.setdefault(key, set()).add(tlabel)
        else:
            failed_per_job.setdefault(key, set()).add(tlabel)

    return records, ok_per_job, failed_per_job, excluded_jobs


class _EnsembleScheduler:
    """Trådtrygg dynamisk K-av-M-koordinator som sikrar K ulike modellar per bilete."""

    def __init__(
        self,
        jobs: list[TranscriptionJob],
        targets: list[ModelTarget],
        *,
        votes_needed: int,
        initial_ok: dict[str, set[str]],
        initial_failed: dict[str, set[str]],
    ) -> None:
        self._jobs = list(jobs)
        self._job_by_key = {j.key: j for j in jobs}
        self._all_target_labels = {t.label for t in targets}
        self._family_by_label = {t.label: _model_family(t) for t in targets}
        self._votes_needed = max(1, min(votes_needed, len(targets)))

        self._ok: dict[str, set[str]] = {
            j.key: set(initial_ok.get(j.key, ())) for j in jobs
        }
        self._failed: dict[str, set[str]] = {
            j.key: set(initial_failed.get(j.key, ())) for j in jobs
        }
        self._in_flight: dict[str, set[str]] = {j.key: set() for j in jobs}
        self._cond = threading.Condition()

    def _is_job_done_locked(self, key: str) -> bool:
        ok_n = len(self._ok[key])
        if ok_n >= self._votes_needed:
            return True
        if self._in_flight[key]:
            return False
        remaining_possible = self._all_target_labels - self._ok[key] - self._failed[key]
        return len(remaining_possible) == 0

    def _all_done_locked(self) -> bool:
        return all(self._is_job_done_locked(j.key) for j in self._jobs)

    def acquire(self, target: ModelTarget) -> TranscriptionJob | None:
        """Hent neste gyldige jobb for dette målet, eller None når alt er ferdig."""
        tlabel = target.label
        tfam = self._family_by_label[tlabel]

        with self._cond:
            while True:
                diverse_candidate: TranscriptionJob | None = None
                fallback_candidate: TranscriptionJob | None = None

                for job in self._jobs:
                    k = job.key
                    ok_set = self._ok[k]
                    inflight_set = self._in_flight[k]
                    failed_set = self._failed[k]

                    if len(ok_set) + len(inflight_set) >= self._votes_needed:
                        continue
                    if tlabel in ok_set or tlabel in inflight_set or tlabel in failed_set:
                        continue

                    used_families = {
                        self._family_by_label[m]
                        for m in (ok_set | inflight_set)
                        if m in self._family_by_label
                    }
                    if tfam not in used_families:
                        diverse_candidate = job
                        break
                    if fallback_candidate is None:
                        fallback_candidate = job

                chosen = diverse_candidate or fallback_candidate
                if chosen is not None:
                    self._in_flight[chosen.key].add(tlabel)
                    return chosen

                if self._all_done_locked():
                    return None

                # Vent til eit pågåande kall blir ferdig (kan opne ein plass ved feil eller fullføre alt)
                self._cond.wait(timeout=0.5)

    def release(self, job_key: str, target: ModelTarget, *, succeeded: bool) -> None:
        """Frigjer jobb etter fullført eller feila kall."""
        tlabel = target.label
        with self._cond:
            self._in_flight[job_key].discard(tlabel)
            if succeeded:
                self._ok[job_key].add(tlabel)
            else:
                self._failed[job_key].add(tlabel)
            self._cond.notify_all()


def run_ensemble(
    jobs: list[TranscriptionJob],
    targets: list[ModelTarget],
    out_dir: Path,
    *,
    votes_needed: int = 3,
    classifier_mode: str = "hybrid",
    resume: bool = True,
    retry_errors: bool = False,
    max_retries: int = 1,
    classify_workers: int = 4,
    visual_classifier: FastVisualClassifier | None = None,
    templates_dir: Path | None = None,
) -> dict[str, Any]:
    """Køyr K-av-M parallell transkribering og bygg samrøyst + review_queue etterpå."""
    if not targets:
        raise ValueError("Minst eitt modellmål må oppgjevast.")
    effective_votes = max(1, min(votes_needed, len(targets)))

    out_dir.mkdir(parents=True, exist_ok=True)
    votes_jsonl = out_dir / "votes.jsonl"
    t_start = time.monotonic()

    if not resume and votes_jsonl.exists():
        votes_jsonl.unlink()

    all_votes, initial_ok, initial_failed, excluded_keys = (
        _load_existing_votes(votes_jsonl, retry_errors=retry_errors)
        if resume
        else ([], {}, {}, set())
    )

    write_lock = threading.Lock()
    print_lock = threading.Lock()

    def _append_vote(rec: dict[str, Any]) -> None:
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with write_lock:
            all_votes.append(rec)
            with votes_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()

    # Steg 1: Rask CPU-klassifisering for å luke ut blanke/skilleark/kart før 5-modell-poolen
    preclassified_map: dict[str, VisualClassification] = {}
    active_jobs: list[TranscriptionJob] = []
    pre_excluded = 0
    already_satisfied = 0

    candidates_for_precls = [
        j
        for j in jobs
        if j.key not in excluded_keys and len(initial_ok.get(j.key, ())) < effective_votes
    ]
    already_satisfied = len(jobs) - len(candidates_for_precls)
    if already_satisfied > 0:
        print(
            f"[ENSEMBLE] Resume: {already_satisfied} bilete allereie ferdige/ekskluderte, "
            f"{len(candidates_for_precls)} treng fleire røyster.",
            flush=True,
        )

    if classifier_mode in {"visual", "hybrid"} and candidates_for_precls:
        vclf = visual_classifier or get_default_classifier()
        t_cls = time.monotonic()
        pre_corrupt = 0

        def _precls(
            job: TranscriptionJob,
        ) -> tuple[TranscriptionJob, VisualClassification | None, str | None]:
            try:
                return job, vclf.classify(job.image_path, knr=job.knr, expected_level=job.level), None
            except Exception as exc:
                return job, None, str(exc)

        with ThreadPoolExecutor(max_workers=max(1, classify_workers)) as pool:
            for job, vres, cls_err in pool.map(_precls, candidates_for_precls):
                if vres is None:
                    rec = {
                        "job_key": job.key,
                        "source_folder": job.source_folder,
                        "image": str(job.image_path),
                        "knr": job.knr,
                        "level": job.level,
                        "provider": "visual_prefilter",
                        "model": "fast-visual-v1",
                        "target_label": "visual_prefilter",
                        "classifier_mode": classifier_mode,
                        "classifier_used": "visual",
                        "status": "error",
                        "error": cls_err or "Korrupt eller uleseleg biletfil",
                        "elapsed_seconds": 0.0,
                    }
                    _append_vote(rec)
                    pre_corrupt += 1
                    continue
                preclassified_map[job.key] = vres
                if vres.ekskluder and (classifier_mode == "visual" or not vres.needs_review):
                    rec = {
                        "job_key": job.key,
                        "source_folder": job.source_folder,
                        "image": str(job.image_path),
                        "knr": job.knr,
                        "level": job.level,
                        "provider": "visual_prefilter",
                        "model": "fast-visual-v1",
                        "target_label": "visual_prefilter",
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
                    _append_vote(rec)
                    pre_excluded += 1
                else:
                    active_jobs.append(job)

        corrupt_note = f", {pre_corrupt} korrupte/tomme hoppa over" if pre_corrupt else ""
        print(
            f"[ENSEMBLE] Visuell forhåndssjekk ferdig på {time.monotonic() - t_cls:.2f}s: "
            f"{pre_excluded} ekskludert utan LLM{corrupt_note}, {len(active_jobs)} sendt til {effective_votes}-av-{len(targets)}-pool.",
            flush=True,
        )
    else:
        active_jobs = list(candidates_for_precls)

    # Steg 2: Køyr alle M modellar parallelt til kvart aktivt bilete har K gyldige røyster
    scheduler = _EnsembleScheduler(
        active_jobs,
        targets,
        votes_needed=effective_votes,
        initial_ok=initial_ok,
        initial_failed=initial_failed,
    )
    votes_done = {"n": 0}
    target_votes_total = sum(
        max(0, effective_votes - len(initial_ok.get(j.key, ()))) for j in active_jobs
    )
    provider_sems: dict[str, threading.BoundedSemaphore] = {
        prov: threading.BoundedSemaphore(limit)
        for prov, limit in PROVIDER_MAX_INFLIGHT.items()
    }

    def _worker(target: ModelTarget, worker_idx: int) -> None:
        client = create_client(provider=target.provider, model=target.model)
        sem = provider_sems.get(target.provider)
        while True:
            job = scheduler.acquire(target)
            if job is None:
                return

            last_exc: Exception | None = None
            rec: dict[str, Any] | None = None
            max_attempts = max(max_retries, 3) + 1 if max_retries > 0 else 1
            for attempt in range(max_attempts):
                try:
                    if sem is not None:
                        with sem:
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
                    else:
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
                    if any(code in msg for code in ("HTTP 401", "HTTP 402", "HTTP 403", "HTTP 404")):
                        break
                    # Ikkje kast bort 60s på å prøve på nytt ved avkutta/ugyldig JSON – lat ein annan modell ta over straks
                    if isinstance(exc, (json.JSONDecodeError, ValueError)):
                        break
                    is_rate_limit = "HTTP 429" in msg
                    allowed_retries = max(max_retries, 3) if is_rate_limit else max_retries
                    if attempt < allowed_retries:
                        backoff = (2.0 * (2**attempt)) if is_rate_limit else (1.5 * (attempt + 1))
                        time.sleep(backoff)
                    else:
                        break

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

            rec["job_key"] = job.key
            rec["source_folder"] = job.source_folder
            rec["target_label"] = target.label
            _append_vote(rec)

            succeeded = rec.get("status") in {"ok", "excluded", "prompt_bundle"}
            scheduler.release(job.key, target, succeeded=succeeded)

            with print_lock:
                votes_done["n"] += 1
                st = rec.get("status", "?")
                el = rec.get("elapsed_seconds", 0.0)
                opp = rec.get("oppslag") or "-"
                detail = (
                    f"feil={_short_error_tag(str(rec.get('error') or ''))}"
                    if st == "error"
                    else f"oppslag={opp}, {el}s"
                )
                print(
                    f"[RØYST {votes_done['n']}/{target_votes_total}] "
                    f"[{target.label}#{worker_idx}] {st:<10} {job.key} ({detail})",
                    flush=True,
                )

    threads: list[threading.Thread] = []
    if active_jobs:
        for target in targets:
            for idx in range(1, target.concurrency + 1):
                t = threading.Thread(
                    target=_worker,
                    args=(target, idx),
                    name=f"ens-{target.label}-{idx}",
                    daemon=True,
                )
                t.start()
                threads.append(t)
        for t in threads:
            t.join()

    # Steg 3: Bygg felt-for-felt samrøyst over alle innsamla røyster
    priority_labels = [t.label for t in targets]
    consensus_res = build_ensemble_consensus(
        all_votes,
        out_dir=out_dir,
        model_priority=priority_labels,
    )
    summary = consensus_res["summary"]
    summary["votes_needed"] = effective_votes
    summary["targets"] = [t.spec for t in targets]
    summary["pre_excluded_visual"] = pre_excluded
    summary["wall_clock_seconds"] = round(time.monotonic() - t_start, 2)
    summary["votes_jsonl"] = str(votes_jsonl)

    (out_dir / "ensemble_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"summary": summary, "items": consensus_res["items"]}


def add_ensemble_arguments(parser: argparse.ArgumentParser) -> None:
    """Legg til CLI-argument for 3-av-5 parallell ensemble + samrøyst."""
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_MINI_ROOT,
        help=f"Rotmappe med <knr>/<nivå>/*.jpg (standard: {DEFAULT_MINI_ROOT}).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Alternativt: køyr mot data/schema_samples/manifest.json i staden for --root.",
    )
    parser.add_argument("--only", nargs="*", default=None, help="Filtrer manifest-bilete på delstreng.")
    parser.add_argument("--knr", nargs="*", default=None, help="Filtrer på kommunenummer (med --root).")
    parser.add_argument("--level", nargs="*", default=None, help="Filtrer på nivåkode (med --root).")
    parser.add_argument("--exclude-level", nargs="*", default=None, help="Hopp over oppgitte nivå.")
    parser.add_argument("--limit", type=int, default=None, help="Maks antal bilete totalt.")
    parser.add_argument("--limit-per-folder", type=int, default=None, help="Maks bilete per mappe.")
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        help=(
            "Modellmål i poolen ('provider:model[@samtidige]'). Kan gjentakast. "
            "Standard er 5-modell-poolen (lokal Gemma + UiB GLM-Flash + NTNU GLM-Flash + NTNU Qwen + NTNU Kimi)."
        ),
    )
    parser.add_argument(
        "--votes",
        type=int,
        default=3,
        help="Kor mange ulike modellar som skal tolke kvar side (standard: 3).",
    )
    parser.add_argument(
        "--classifier",
        choices=VALID_CLASSIFIER_MODES,
        default="hybrid",
        help="Klassifiseringsmodus før transkribering (standard: hybrid).",
    )
    parser.add_argument("--classify-workers", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--no-check-models", action="store_true")
    parser.add_argument("--skip-missing-models", action="store_true")
    parser.add_argument("--dry-run", action="store_true")


def cmd_ensemble(args: argparse.Namespace) -> int:
    root = find_project_root()
    raw_targets = args.target or list(DEFAULT_ENSEMBLE_TARGETS)
    targets = [parse_target_spec(spec) for spec in raw_targets]

    if args.manifest is not None:
        jobs = load_manifest_jobs(args.manifest, only=args.only, limit=args.limit)
    else:
        jobs = discover_mini_jobs(
            args.root,
            knrs=args.knr,
            levels=args.level,
            exclude_levels=args.exclude_level,
            limit=args.limit,
            limit_per_folder=args.limit_per_folder,
        )

    if not jobs:
        print("Ingen bilete funne med valde filter.", file=sys.stderr)
        return 1

    if not args.no_check_models:
        checks = check_target_models(targets)
        active_targets: list[ModelTarget] = []
        missing = False
        for t in targets:
            ok, msg, _avail = checks[t.spec]
            if ok:
                print(f"[KLAR] {t.spec}")
                active_targets.append(t)
            else:
                missing = True
                print(f"[FEIL] {t.spec}: {msg}", file=sys.stderr)
        if missing and not args.skip_missing_models:
            print(
                "Avbryt fordi eitt eller fleire modellmål manglar. Bruk --skip-missing-models eller juster --target.",
                file=sys.stderr,
            )
            return 2
        targets = active_targets
        if not targets:
            print("Ingen tilgjengelege modellar att.", file=sys.stderr)
            return 2

    out_dir = args.out_dir or (root / "data" / "batch_runs" / f"ensemble_{time.strftime('%Y%m%d_%H%M%S')}")

    if args.dry_run:
        overview = summarize_jobs(jobs)
        eff_votes = min(args.votes, len(targets))
        print(
            f"\n[DRY-RUN] {overview['total_images']} bilete ({overview['municipalities']} kommunar), "
            f"{eff_votes} røyster per side frå {len(targets)} parallelle modellar -> {out_dir}"
        )
        for t in targets:
            print(f"  - {t.spec} (familie: {_model_family(t)})")
        return 0

    res = run_ensemble(
        jobs,
        targets,
        out_dir,
        votes_needed=args.votes,
        classifier_mode=args.classifier,
        resume=not args.no_resume,
        retry_errors=args.retry_errors,
        max_retries=args.max_retries,
        classify_workers=args.classify_workers,
    )
    print("\n" + render_consensus_markdown(res["summary"], res["items"]))
    print(
        f"Ferdig på {res['summary']['wall_clock_seconds']}s! "
        f"Samrøyst: {out_dir / 'consensus.jsonl'} | Konfliktkø: {out_dir / 'review_queue.jsonl'}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="census1920-ensemble",
        description="3-av-5 parallell transkribering med automatisk felt-for-felt samrøyst.",
    )
    add_ensemble_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return cmd_ensemble(args)
    except (LLMError, FileNotFoundError, ValueError) as exc:
        print(f"Feil: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

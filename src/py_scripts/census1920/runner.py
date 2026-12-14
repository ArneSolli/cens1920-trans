"""CLI for validering, klassifisering og testkøyring av 1920-skjemamalar."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from py_scripts.census1920.classify import classify_image, inspect_image_geometry
from py_scripts.census1920.taxonomy import (
    default_templates_dir,
    normalize_knr,
    normalize_level,
    resolve_template_id,
    resolve_template_path,
    resolve_template_path_by_id,
)
from py_scripts.census1920.templates import (
    build_transcription_prompts,
    extract_json_object,
    generate_template_from_images,
    load_template,
    validate_template_dict,
    validate_transcription_output,
)
from py_scripts.census1920.visual_classifier import (
    FastVisualClassifier,
    VisualClassification,
    get_default_classifier,
)
from py_scripts.config import VALID_PROVIDERS, find_project_root
from py_scripts.llm import LLMClient, LLMError, create_client

VALID_CLASSIFIER_MODES: tuple[str, ...] = ("hybrid", "visual", "llm", "none")


def map_manifest_pages_to_oppslag(level: str, pages: str) -> str:
    """Overset 'pages'-feltet i manifest.json til eksakt oppslagsnamn i template."""
    if level in {"08korrespondanse", "09sammendrag"}:
        return "standard"
    if pages == "4+1":
        return "oppslag_4_1"
    if pages == "2+3":
        if level in {"03husliste", "04hushaldsliste", "04husoghushald"}:
            return "oppslag_2_3"
        return "side_2_3"
    if pages in {"1", "2", "4"}:
        return f"side_{pages}"
    return "standard"


def cmd_validate(args: argparse.Namespace) -> int:
    root = find_project_root()
    tdir = args.templates_dir or default_templates_dir(root)
    files = sorted(tdir.glob("*.json"))
    if not files:
        print(f"Ingen JSON-templates funne i {tdir}", file=sys.stderr)
        return 1

    all_ok = True
    print(f"Validerer {len(files)} JSON-templates i {tdir}:")
    for path in files:
        data = load_template(path)
        errs = validate_template_dict(data)
        if errs:
            all_ok = False
            print(f"  [FEIL] {path.name}: {'; '.join(errs)}")
        else:
            oppslag_list = ", ".join(data["oppslag"].keys())
            print(f"  [OK  ] {path.name:<30} ({data['meta']['omrade']:<6}) oppslag: {oppslag_list}")

    manifest_path = root / "data" / "schema_samples" / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        samples = manifest.get("samples") or []
        print(f"\nSjekkar {len(samples)} referansebilete i {manifest_path.name}:")
        for sample in samples:
            img_path = manifest_path.parent / sample["local"]
            if not img_path.is_file():
                all_ok = False
                print(f"  [FEIL] Manglar fil: {img_path}")
                continue
            geom = inspect_image_geometry(img_path)
            if sample["area"] == "meta":
                print(
                    f"  [META] {sample['local']:<58} "
                    f"{geom.width}x{geom.height} ({geom.aspect_ratio:.2f}, {geom.layout_hint})"
                )
                continue
            tid = resolve_template_id(sample["knr"], sample["level"])
            tpath = resolve_template_path(sample["knr"], sample["level"], templates_dir=tdir)
            tmpl = load_template(tpath)
            oppslag = map_manifest_pages_to_oppslag(sample["level"], sample["pages"])
            if oppslag not in tmpl["oppslag"]:
                all_ok = False
                print(f"  [FEIL] {sample['local']} -> {tid} manglar oppslag '{oppslag}'")
            else:
                extra = (
                    f", est. {geom.estimated_sammendrag_columns} kol"
                    if sample["level"] == "09sammendrag"
                    else ""
                )
                print(
                    f"  [OK  ] {sample['local']:<58} -> {tid}:{oppslag} "
                    f"[{geom.width}x{geom.height}, {geom.aspect_ratio:.2f}{extra}]"
                )

    return 0 if all_ok else 1


def run_single_sample(
    *,
    image_path: Path,
    knr: str,
    level: str,
    provider: str | None = None,
    model: str | None = None,
    oppslag_override: str | None = None,
    template_id_override: str | None = None,
    skip_classify: bool = False,
    classifier_mode: str = "hybrid",
    visual_classifier: FastVisualClassifier | None = None,
    preclassified: VisualClassification | None = None,
    client: LLMClient | None = None,
    templates_dir: Path | None = None,
) -> dict[str, Any]:
    """Køyr klassifisering (visuell/hybrid/LLM) + transkribering + JSON-validering på eitt bilete."""
    t0 = time.monotonic()
    norm_knr = normalize_knr(knr)
    norm_level = normalize_level(level, knr=norm_knr, allow_diverse=True)

    mode = "none" if skip_classify else classifier_mode.strip().lower()
    if mode not in VALID_CLASSIFIER_MODES:
        raise ValueError(
            f"Ugyldig classifier_mode '{classifier_mode}'. Gyldige val: {', '.join(VALID_CLASSIFIER_MODES)}."
        )

    geometry = preclassified.geometry if preclassified is not None else inspect_image_geometry(image_path)

    # 10kart blir alltid ekskludert utan å kalle LLM
    if norm_level == "10kart":
        return {
            "image": str(image_path),
            "knr": norm_knr,
            "level": norm_level,
            "provider": client.provider_name if client else (provider or "none"),
            "model": client.model if client else (model or ""),
            "classifier_mode": mode,
            "classifier_used": "taxonomy",
            "status": "excluded",
            "classification": {
                "sidetype": "kart",
                "ekskluder": True,
                "template_id": None,
                "oppslag": None,
                "har_17ab": None,
                "begrunnelse": "Kart-mappe (10kart) – ikkje transkriberbart skjema.",
                "geometry": geometry.to_dict(),
            },
            "transcription": {
                "sidetype": "kart",
                "ekskluder": True,
                "oppslag": None,
                "data": None,
                "merknader": "Kart-mappe (10kart) – ekskludert før transkribering.",
            },
            "validation_errors": [],
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }

    visual_res: VisualClassification | None = None
    llm_cls = None
    classifier_used = "none"
    chosen_oppslag = oppslag_override
    chosen_template_id = template_id_override
    har_17ab_hint: bool | None = None

    # Steg 1: Rask, LLM-fri visuell klassifisering (i 'visual' og 'hybrid')
    if mode in {"visual", "hybrid"}:
        if preclassified is not None:
            visual_res = preclassified
        else:
            vclf = visual_classifier or get_default_classifier()
            visual_res = vclf.classify(image_path, knr=norm_knr, expected_level=norm_level)
        classifier_used = "visual"
        har_17ab_hint = visual_res.har_17ab

        # Dersom biletet sikkert skal ekskluderast (blank, skilleark, filmplakat, arkivnotat),
        # returner med éin gong utan å opprette eller kalle nokon LLM-klient.
        if visual_res.ekskluder and (mode == "visual" or not visual_res.needs_review):
            return {
                "image": str(image_path),
                "knr": norm_knr,
                "level": norm_level,
                "provider": client.provider_name if client else (provider or "none"),
                "model": client.model if client else (model or ""),
                "classifier_mode": mode,
                "classifier_used": "visual",
                "status": "excluded",
                "classification": visual_res.to_dict(),
                "transcription": {
                    "sidetype": visual_res.sidetype,
                    "ekskluder": True,
                    "oppslag": None,
                    "data": None,
                    "merknader": visual_res.reason,
                },
                "validation_errors": [],
                "elapsed_seconds": round(time.monotonic() - t0, 2),
            }

        if not visual_res.ekskluder:
            if chosen_template_id is None and visual_res.template_id:
                chosen_template_id = visual_res.template_id
            if chosen_oppslag is None and visual_res.oppslag:
                chosen_oppslag = visual_res.oppslag

    active_client = client or create_client(provider=provider, model=model)

    # Steg 2: LLM-klassifisering (i 'llm'-modus, eller som fallback i 'hybrid' når needs_review=True)
    need_llm_classify = False
    if active_client.provider_name != "antigravity":
        if mode == "llm":
            need_llm_classify = True
        elif mode == "hybrid" and visual_res is not None and (
            visual_res.needs_review or (not visual_res.ekskluder and chosen_oppslag is None)
        ):
            need_llm_classify = True

    if need_llm_classify:
        llm_cls = classify_image(
            image_path,
            active_client,
            knr=norm_knr,
            expected_level=norm_level,
        )
        classifier_used = "hybrid_llm_fallback" if visual_res is not None else "llm"
        if llm_cls.har_17ab is not None:
            har_17ab_hint = llm_cls.har_17ab
        if llm_cls.ekskluder:
            return {
                "image": str(image_path),
                "knr": norm_knr,
                "level": norm_level,
                "provider": active_client.provider_name,
                "model": active_client.model,
                "classifier_mode": mode,
                "classifier_used": classifier_used,
                "status": "excluded",
                "classification": llm_cls.to_dict(),
                "visual_classification": visual_res.to_dict() if visual_res else None,
                "transcription": {
                    "sidetype": llm_cls.sidetype,
                    "ekskluder": True,
                    "oppslag": None,
                    "data": None,
                    "merknader": llm_cls.begrunnelse,
                },
                "validation_errors": [],
                "elapsed_seconds": round(time.monotonic() - t0, 2),
            }
        if oppslag_override is None and llm_cls.oppslag:
            chosen_oppslag = llm_cls.oppslag

    # Steg 3: Last rett JSON-template (støttar også blanda mapper når visuell klassifisering fann template_id)
    if chosen_template_id:
        tpath = resolve_template_path_by_id(chosen_template_id, templates_dir=templates_dir)
    else:
        tpath = resolve_template_path(norm_knr, norm_level, templates_dir=templates_dir)
    template = load_template(tpath)

    # Vel oppslag med trygg fallback om klassifiseringa returnerte ei nærskyld nemning
    available_oppslag = list(template["oppslag"].keys())
    if chosen_oppslag not in available_oppslag:
        if len(available_oppslag) == 1:
            chosen_oppslag = available_oppslag[0]
        elif chosen_oppslag == "side_2_3" and "oppslag_2_3" in available_oppslag:
            chosen_oppslag = "oppslag_2_3"
        elif chosen_oppslag == "oppslag_2_3" and "side_2_3" in available_oppslag:
            chosen_oppslag = "side_2_3"
        else:
            chosen_oppslag = available_oppslag[0]

    extra_parts = [
        f"Biletstorleik: {geometry.width}x{geometry.height} px "
        f"(forhold {geometry.aspect_ratio:.2f}, hint: {geometry.layout_hint})."
    ]
    if har_17ab_hint is not None:
        extra_parts.append(
            f"Visuell forhåndssjekk for spm 17a/17b på side 2: {'trykt' if har_17ab_hint else 'ikkje trykt'}."
        )
    extra_ctx = " ".join(extra_parts)

    system, user = build_transcription_prompts(
        template,
        chosen_oppslag,
        knr=norm_knr,
        extra_context=extra_ctx,
    )
    dense_page = norm_level == "09sammendrag" or chosen_oppslag in {"side_2_3", "oppslag_2_3"}
    resp = active_client.chat(
        user,
        system=system,
        images=[image_path],
        temperature=0.0,
        max_tokens=16384 if dense_page else 4096,
        json_mode=True,
    )

    primary_cls = (
        llm_cls.to_dict()
        if llm_cls is not None
        else (visual_res.to_dict() if visual_res is not None else None)
    )

    if active_client.provider_name == "antigravity":
        return {
            "image": str(image_path),
            "knr": norm_knr,
            "level": norm_level,
            "template_id": template["meta"]["id"],
            "oppslag": chosen_oppslag,
            "provider": active_client.provider_name,
            "model": active_client.model,
            "classifier_mode": mode,
            "classifier_used": classifier_used,
            "status": "prompt_bundle",
            "geometry": geometry.to_dict(),
            "classification": primary_cls,
            "prompt_bundle": resp.text,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }

    parsed = extract_json_object(resp.text)
    val_errors = validate_transcription_output(parsed, template, chosen_oppslag)
    status = "excluded" if parsed.get("ekskluder") else ("ok" if not val_errors else "validation_error")

    return {
        "image": str(image_path),
        "knr": norm_knr,
        "level": norm_level,
        "template_id": template["meta"]["id"],
        "oppslag": chosen_oppslag,
        "provider": active_client.provider_name,
        "model": resp.model,
        "classifier_mode": mode,
        "classifier_used": classifier_used,
        "status": status,
        "classification": primary_cls,
        "visual_classification": visual_res.to_dict() if (visual_res and llm_cls) else None,
        "transcription": parsed,
        "validation_errors": val_errors,
        "usage": resp.usage,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


def cmd_transcribe(args: argparse.Namespace) -> int:
    result = run_single_sample(
        image_path=args.image,
        knr=args.knr,
        level=args.level,
        provider=args.provider,
        model=args.model,
        oppslag_override=args.oppslag,
        skip_classify=args.skip_classify,
        classifier_mode=args.classifier,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
        print(f"Lagra resultat til {args.out}")
    else:
        print(rendered)
    return 0 if result["status"] in {"ok", "excluded", "prompt_bundle"} else 1


def cmd_test_samples(args: argparse.Namespace) -> int:
    root = find_project_root()
    manifest_path = root / "data" / "schema_samples" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = manifest["samples"]

    if args.only:
        filters = [f.lower() for f in args.only]
        samples = [
            s
            for s in samples
            if any(f in s["local"].lower() or f in s["level"].lower() for f in filters)
        ]

    if args.limit:
        samples = samples[: args.limit]

    provider_label = args.provider or "default"
    out_dir = args.out_dir or (root / "data" / "test_runs" / provider_label)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    failures = 0

    for sample in samples:
        img_path = manifest_path.parent / sample["local"]
        is_meta = sample["area"] == "meta"
        level_arg = "05personseddel" if is_meta else sample["level"]
        expected_oppslag = (
            None if is_meta else map_manifest_pages_to_oppslag(sample["level"], sample["pages"])
        )

        if args.classifier is not None:
            sample_mode = args.classifier
            use_override = sample_mode == "none" and not is_meta
        elif args.auto_classify or is_meta:
            sample_mode = "hybrid"
            use_override = False
        else:
            sample_mode = "none"
            use_override = True

        try:
            res = run_single_sample(
                image_path=img_path,
                knr=sample["knr"],
                level=level_arg,
                provider=args.provider,
                model=args.model,
                oppslag_override=expected_oppslag if use_override else None,
                classifier_mode=sample_mode,
            )
            stem = Path(sample["local"]).stem
            out_file = out_dir / f"{sample['area']}_{sample['level']}_{stem}.json"
            out_file.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

            ok = (
                res["status"] == "excluded"
                if is_meta
                else res["status"] in {"ok", "prompt_bundle"}
            )
            if not ok:
                failures += 1

            cls_oppslag = (res.get("classification") or {}).get("oppslag")
            oppslag_match = (
                "EXCL"
                if is_meta and res["status"] == "excluded"
                else (
                    f"{res.get('oppslag')}"
                    + (f" (forventa {expected_oppslag})" if cls_oppslag and cls_oppslag != expected_oppslag else "")
                )
            )
            mark = "OK  " if ok else "FEIL"
            print(
                f"[{mark}] {sample['local']:<55} -> {res['status']:<10} "
                f"oppslag={oppslag_match} ({res['elapsed_seconds']}s)"
            )
            summary_rows.append(
                {
                    "sample": sample["local"],
                    "expected_meta_exclude": is_meta,
                    "expected_oppslag": expected_oppslag,
                    "status": res["status"],
                    "detected_oppslag": cls_oppslag or res.get("oppslag"),
                    "validation_errors": res.get("validation_errors", []),
                    "elapsed_seconds": res["elapsed_seconds"],
                    "output_file": str(out_file),
                }
            )
        except Exception as exc:
            failures += 1
            print(f"[FEIL] {sample['local']:<55} -> UNNTAK: {exc}")
            summary_rows.append(
                {"sample": sample["local"], "status": "error", "error": str(exc)}
            )

    report_path = out_dir / "_summary.json"
    report_path.write_text(json.dumps(summary_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nFerdig! {len(samples) - failures}/{len(samples)} OK. Rapport: {report_path}")
    return 0 if failures == 0 else 1


def cmd_generate_template(args: argparse.Namespace) -> int:
    client = create_client(args.provider, model=args.model)
    tmpl = generate_template_from_images(
        client,
        args.images,
        template_id=args.id,
        niva=args.niva or args.id,
        omrade=args.omrade,
        skjemanavn=args.skjemanavn,
        oppslag_names=args.oppslag,
        extra_instructions=args.instructions,
        out_path=args.out,
    )
    if args.out is not None:
        print(f"Genererte og validerte template '{tmpl['meta']['id']}' -> {args.out}")
    else:
        print(json.dumps(tmpl, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    from py_scripts.census1920.batch import add_batch_arguments, cmd_batch
    from py_scripts.census1920.consensus import add_consensus_arguments, cmd_consensus
    from py_scripts.census1920.convert_batch4 import (
        add_convert_batch4_arguments,
        add_export_odta_arguments,
        cmd_convert_batch4,
        cmd_export_odta,
    )
    from py_scripts.census1920.ensemble import add_ensemble_arguments, cmd_ensemble
    from py_scripts.census1920.fasit import (
        add_convert_fasit_arguments,
        add_eval_fasit_arguments,
        cmd_convert_fasit,
        cmd_eval_fasit,
    )
    from py_scripts.census1920.merge_batches import add_merge_batches_arguments, cmd_merge_batches
    from py_scripts.census1920.parallel import add_compare_arguments, cmd_compare

    parser = argparse.ArgumentParser(
        prog="census1920",
        description="Validering, klassifisering, parallell 3-av-5 ensemble + samrøyst og batch-transkribering for Folketellinga 1920.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Valider alle JSON-templates og sjekk referansebileta.")
    p_val.add_argument("--templates-dir", type=Path, default=None)
    p_val.set_defaults(func=cmd_validate)

    p_tr = sub.add_parser("transcribe", help="Klassifiser og transkriber eitt enkelt 1920-bilete.")
    p_tr.add_argument("image", type=Path)
    p_tr.add_argument("--knr", required=True, help="4-sifra kommunenummer (t.d. 0204, 0431, 2012).")
    p_tr.add_argument("--level", required=True, help="Nivåkode eller mappenamn (t.d. 05personseddel).")
    p_tr.add_argument("--oppslag", default=None, help="Valfri overstyring av oppslag.")
    p_tr.add_argument(
        "--classifier",
        choices=VALID_CLASSIFIER_MODES,
        default="hybrid",
        help="Klassifiseringsmodus: hybrid (visuell + LLM-fallback ved uvisse), visual (kun CPU), llm, eller none.",
    )
    p_tr.add_argument("--skip-classify", action="store_true", help="Alias for --classifier none.")
    p_tr.add_argument("--provider", choices=VALID_PROVIDERS, default=None)
    p_tr.add_argument("--model", default=None)
    p_tr.add_argument("--out", type=Path, default=None)
    p_tr.set_defaults(func=cmd_transcribe)

    p_ts = sub.add_parser("test-samples", help="Testkøyr oppsettet på referansebileta i manifest.json.")
    p_ts.add_argument("--provider", choices=VALID_PROVIDERS, default=None)
    p_ts.add_argument("--model", default=None)
    p_ts.add_argument("--only", nargs="*", default=None, help="Filtrer på delstreng i lokal sti eller nivå.")
    p_ts.add_argument("--limit", type=int, default=None)
    p_ts.add_argument(
        "--classifier",
        choices=VALID_CLASSIFIER_MODES,
        default=None,
        help="Klassifiseringsmodus for alle referansebileta (hybrid, visual, llm, none).",
    )
    p_ts.add_argument("--auto-classify", action="store_true", help="Køyr hybrid klassifisering (visuell + LLM-fallback) før transkribering.")
    p_ts.add_argument("--out-dir", type=Path, default=None)
    p_ts.set_defaults(func=cmd_test_samples)

    p_cmp = sub.add_parser(
        "compare",
        help="Køyr og samanlikn fleire LLM-modellar parallelt (alle modellar tolkar alle bilete).",
    )
    add_compare_arguments(p_cmp)
    p_cmp.set_defaults(func=cmd_compare)

    p_bat = sub.add_parser(
        "batch",
        help="Batch-klassifisering og 1-modell/delt-kø transkribering av /scan2/cens/daimg/1920/mini.",
    )
    add_batch_arguments(p_bat)
    p_bat.set_defaults(func=cmd_batch)

    p_ens = sub.add_parser(
        "ensemble",
        help="K-av-M parallell transkribering (t.d. 3 røyster frå 5 modellar) + automatisk samrøyst.",
    )
    add_ensemble_arguments(p_ens)
    p_ens.set_defaults(func=cmd_ensemble)

    p_con = sub.add_parser(
        "consensus",
        help="Lag felt-for-felt samrøyst og review_queue.jsonl frå eksisterande votes.jsonl eller compare-mappe.",
    )
    add_consensus_arguments(p_con)
    p_con.set_defaults(func=cmd_consensus)

    p_cb4 = sub.add_parser(
        "convert-batch4",
        help="Konverter eksterne batch4-transkripsjonar (husliste, husholdn, husoghhl, personse) til v2.0-malar under /scan2/cens/odta/1920.",
    )
    add_convert_batch4_arguments(p_cb4)
    p_cb4.set_defaults(func=cmd_convert_batch4)

    p_odta = sub.add_parser(
        "export-odta",
        help="Eksporter samrøyst-filer (01hovedliste, 02kretsliste, 09sammendrag) frå ensemble til /scan2/cens/odta/1920/komm/<knr>/.",
    )
    add_export_odta_arguments(p_odta)
    p_odta.set_defaults(func=cmd_export_odta)

    p_mb = sub.add_parser(
        "merge-batches",
        help="Samanlikn og bygg felt-for-felt samrøyst på tvers av konverterte batchar (batch0..4) til /scan2/cens/odta/1920/sams.",
    )
    add_merge_batches_arguments(p_mb)
    p_mb.set_defaults(func=cmd_merge_batches)

    p_cf = sub.add_parser(
        "convert-fasit",
        help="Konverter fasitg/ til v2.0-malar i data/fasit/.",
    )
    add_convert_fasit_arguments(p_cf)
    p_cf.set_defaults(func=cmd_convert_fasit)

    p_ef = sub.add_parser(
        "eval-fasit",
        help="Evaluer modellar, ensemble eller sams/odta mot fasiten med CER, WER og feilstatistikk.",
    )
    add_eval_fasit_arguments(p_ef)
    p_ef.set_defaults(func=cmd_eval_fasit)

    p_gt = sub.add_parser(
        "generate-template",
        help="Generer ein v2.0 JSON-template frå eitt eller fleire JPG-bilete via Google Gemini (standard: gemini-4-hydrogen).",
    )
    p_gt.add_argument("images", nargs="+", type=Path, help="Sti til eitt eller fleire JPG-bilete av skjemaet.")
    p_gt.add_argument("--id", required=True, help="Template-ID (t.d. 03husliste_by).")
    p_gt.add_argument("--niva", default=None, help="Nivåkode (standard: same som --id).")
    p_gt.add_argument("--omrade", default="felles", choices=["by", "land", "felles"])
    p_gt.add_argument("--skjemanavn", default=None, help="Lesbart namn på skjemaet.")
    p_gt.add_argument("--oppslag", nargs="*", default=None, help="Namn på fysiske oppslag (t.d. side_1 side_2).")
    p_gt.add_argument("--provider", default="google", choices=list(VALID_PROVIDERS))
    p_gt.add_argument("--model", default="gemini-4-hydrogen", help="Modellnamn (standard: gemini-4-hydrogen).")
    p_gt.add_argument("--instructions", default=None, help="Valfrie ekstra instruksjonar til modellen.")
    p_gt.add_argument("--out", type=Path, default=None, help="Lagre ferdig JSON-template til fil.")
    p_gt.set_defaults(func=cmd_generate_template)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (LLMError, FileNotFoundError, ValueError) as exc:
        print(f"Feil: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

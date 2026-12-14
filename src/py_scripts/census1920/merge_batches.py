"""Parallell felt-for-felt samrøyst på tvers av dei konverterte batch-køyringane (batch0, batch1, batch2, batch4).

Les `<batch_dir>/komm/<knr>/<level>.jsonl` for kvar kommune og kvart skjemanivå, byggjer samrøyst
via `build_image_consensus` (med rask eksakt-likskap-snarveg når alle batchar er 100 % einige),
og skriv resultatet til `<out_root>/komm/<knr>/<level>.jsonl` (standard `/scan2/cens/odta/1920/sams`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from py_scripts.census1920.consensus import build_image_consensus

DEFAULT_BATCH_SPECS: tuple[str, ...] = (
    "batch4:/scan2/cens/odta/1920/batch4",
    "batch1:/scan2/cens/odta/1920/tmp/batch1",
    "batch2:/scan2/cens/odta/1920/tmp/batch2",
    "batch0:/scan2/cens/odta/1920/tmp/batch0",
)
DEFAULT_SAMS_OUT = Path("/scan2/cens/odta/1920/sams")


def parse_batch_spec(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        name, raw_path = spec.split("=", 1)
    elif ":" in spec:
        name, raw_path = spec.split(":", 1)
    else:
        p = Path(spec)
        return p.name, p
    return name.strip(), Path(raw_path.strip())


def _count_leaf_fields(obj: Any) -> int:
    if isinstance(obj, dict):
        return sum(_count_leaf_fields(v) for v in obj.values())
    if isinstance(obj, list):
        if not obj or not any(isinstance(x, dict) for x in obj):
            return 1
        return sum(_count_leaf_fields(x) for x in obj)
    return 1


def _merge_one_unit(task: tuple[str, str, list[tuple[str, Path]], Path]) -> dict[str, Any]:
    """Slå saman éi `(knr, level)`-fil på tvers av alle batchane og skriv til `out_path`."""
    knr, level, batch_files, out_path = task
    batch_priority = [b for b, _ in batch_files]

    grouped: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for bname, fpath in batch_files:
        with fpath.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                fsid = str(rec.get("fsid") or "")
                opp = str(rec.get("oppslag") or "")
                grouped[(fsid, opp)].append((bname, rec))

    status_counts: Counter[str] = Counter()
    vote_dist: Counter[int] = Counter()
    unanimous_pages = 0
    conflict_pages = 0
    total_fields = 0
    conflict_fields = 0
    model_agreements: dict[str, list[float]] = defaultdict(list)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", buffering=1024 * 256) as out_fh:
        for (fsid, opp) in sorted(grouped.keys()):
            entries = grouped[(fsid, opp)]
            # Hopp over `excluded` (t.d. batch0 personse side 2) og reine `error`-rader når vi har gyldige røyster
            valid_entries = [
                (b, r)
                for b, r in entries
                if r.get("status") in {"ok", "partial_ok"} and isinstance(r.get("consensus_data"), dict)
            ]

            first_rec = (valid_entries[0][1] if valid_entries else entries[0][1])
            job_key = first_rec.get("job_key") or f"{knr}/{level}/{fsid}.jpg"
            tid = first_rec.get("template_id")

            if not valid_entries:
                status_counts["error"] += 1
                vote_dist[0] += 1
                out_rec = {
                    "job_key": job_key,
                    "fsid": fsid,
                    "knr": knr,
                    "level": level,
                    "template_id": tid,
                    "oppslag": opp or None,
                    "status": "error",
                    "votes_total": len(entries),
                    "votes_used": 0,
                    "batches_used": [],
                    "consensus_data": None,
                    "agreement_score": 0.0,
                    "needs_review": True,
                    "conflict_count": 0,
                    "transcription": None,
                }
                out_fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                continue

            # Rask snarveg: dersom alle gyldige batchar gav 100 % identisk consensus_data-JSON
            canon_sigs = {
                json.dumps(r["consensus_data"], ensure_ascii=False, sort_keys=True)
                for _, r in valid_entries
            }
            if len(canon_sigs) == 1:
                chosen_rec = valid_entries[0][1]
                cdata = chosen_rec["consensus_data"]
                n_fields = max(1, _count_leaf_fields(cdata))
                batches_used = [b for b, _ in valid_entries]
                status_counts["ok"] += 1
                vote_dist[len(batches_used)] += 1
                unanimous_pages += 1
                total_fields += n_fields
                for b in batches_used:
                    model_agreements[b].append(1.0)
                out_rec = {
                    "job_key": job_key,
                    "fsid": fsid,
                    "knr": knr,
                    "level": level,
                    "template_id": tid,
                    "oppslag": opp or chosen_rec.get("oppslag"),
                    "status": "ok",
                    "votes_total": len(entries),
                    "votes_used": len(batches_used),
                    "batches_used": batches_used,
                    "consensus_data": cdata,
                    "agreement_score": 1.0,
                    "needs_review": len(batches_used) < 2,
                    "conflict_count": 0,
                    "transcription": chosen_rec.get("transcription"),
                }
                out_fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                continue

            # Elles køyr full felt-for-felt samrøyst (fleirtal + fuzzy + medoid)
            vote_recs = []
            for b, r in valid_entries:
                tr = r.get("transcription") or {
                    "sidetype": "skjema",
                    "ekskluder": False,
                    "oppslag": opp,
                    "data": r["consensus_data"],
                }
                vote_recs.append(
                    {
                        "job_key": job_key,
                        "image": job_key,
                        "knr": knr,
                        "level": level,
                        "template_id": tid,
                        "oppslag": opp,
                        "target_label": b,
                        "status": "ok",
                        "transcription": tr,
                    }
                )

            cons = build_image_consensus(vote_recs, model_priority=batch_priority)
            batches_used = cons["models_used"]
            fstats = cons["field_stats"]
            total_fields += fstats["total_fields"]
            conflict_fields += fstats["conflict"]
            if fstats["conflict"] == 0:
                unanimous_pages += 1
            else:
                conflict_pages += 1
            for b, agr in (cons.get("model_agreement") or {}).items():
                model_agreements[b].append(agr)

            status_counts["ok"] += 1
            vote_dist[len(batches_used)] += 1
            out_rec = {
                "job_key": job_key,
                "fsid": fsid,
                "knr": knr,
                "level": level,
                "template_id": tid,
                "oppslag": opp or cons.get("oppslag"),
                "status": "ok",
                "votes_total": len(entries),
                "votes_used": len(batches_used),
                "batches_used": batches_used,
                "consensus_data": cons["consensus_data"],
                "agreement_score": cons["agreement_score"],
                "needs_review": cons["needs_review"],
                "conflict_count": cons["conflict_count"],
                "transcription": {
                    "sidetype": "skjema",
                    "ekskluder": False,
                    "oppslag": opp or cons.get("oppslag"),
                    "data": cons["consensus_data"],
                    "merknader": None,
                },
            }
            if cons.get("conflicts"):
                out_rec["conflicts"] = cons["conflicts"]
            out_fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

    model_agr_sums = {
        b: (sum(vals), len(vals)) for b, vals in model_agreements.items()
    }
    return {
        "knr": knr,
        "level": level,
        "status_counts": dict(status_counts),
        "vote_dist": dict(vote_dist),
        "unanimous_pages": unanimous_pages,
        "conflict_pages": conflict_pages,
        "total_fields": total_fields,
        "conflict_fields": conflict_fields,
        "model_agr_sums": model_agr_sums,
    }


def merge_batches_to_sams(
    batch_specs: list[tuple[str, Path]],
    out_root: Path,
    *,
    levels: list[str] | None = None,
    knrs: list[str] | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Slå saman alle konverterte batchar til `<out_root>/komm/<knr>/<level>.jsonl`."""
    t0 = time.monotonic()
    level_filter = set(levels) if levels else None
    knr_filter = set(knrs) if knrs else None

    # Finn alle (knr, level) på tvers av alle oppgjevne batchar
    unit_files: dict[tuple[str, str], list[tuple[str, Path]]] = defaultdict(list)
    for bname, broot in batch_specs:
        komm_dir = broot / "komm" if (broot / "komm").is_dir() else broot
        if not komm_dir.is_dir():
            raise FileNotFoundError(f"Fann ikkje kommune-mappe for {bname}: {komm_dir}")
        for knr_dir in sorted(p for p in komm_dir.iterdir() if p.is_dir()):
            knr = knr_dir.name
            if knr_filter and knr not in knr_filter:
                continue
            for jfile in sorted(knr_dir.glob("*.jsonl")):
                lvl = jfile.stem
                if level_filter and lvl not in level_filter:
                    continue
                unit_files[(knr, lvl)].append((bname, jfile))

    if not unit_files:
        raise FileNotFoundError("Fann ingen kommunefiler å slå saman.")

    komm_out = out_root / "komm"
    tasks = [
        (knr, lvl, bfiles, komm_out / knr / f"{lvl}.jsonl")
        for (knr, lvl), bfiles in sorted(unit_files.items())
    ]

    max_workers = workers or min(12, os.cpu_count() or 4)
    by_level: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "municipalities": 0,
            "ok": 0,
            "error": 0,
            "unanimous_pages": 0,
            "conflict_pages": 0,
            "total_fields": 0,
            "conflict_fields": 0,
            "vote_dist": Counter(),
        }
    )
    model_totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])

    done = 0
    total_tasks = len(tasks)
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_merge_one_unit, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            lv = res["level"]
            agg = by_level[lv]
            agg["municipalities"] += 1
            agg["ok"] += res["status_counts"].get("ok", 0)
            agg["error"] += res["status_counts"].get("error", 0)
            agg["unanimous_pages"] += res["unanimous_pages"]
            agg["conflict_pages"] += res["conflict_pages"]
            agg["total_fields"] += res["total_fields"]
            agg["conflict_fields"] += res["conflict_fields"]
            for vn, vc in res["vote_dist"].items():
                agg["vote_dist"][str(vn)] += vc
            for b, (s_val, n_val) in res["model_agr_sums"].items():
                model_totals[b][0] += s_val
                model_totals[b][1] += n_val
            if done % 250 == 0 or done == total_tasks:
                print(
                    f"  [sams {done}/{total_tasks}] {time.monotonic() - t0:.1f}s",
                    flush=True,
                )

    levels_summary = []
    for lv in sorted(by_level.keys()):
        agg = by_level[lv]
        tf = max(1, agg["total_fields"])
        levels_summary.append(
            {
                "level": lv,
                "municipalities": agg["municipalities"],
                "ok_records": agg["ok"],
                "error_records": agg["error"],
                "unanimous_pages": agg["unanimous_pages"],
                "conflict_pages": agg["conflict_pages"],
                "total_fields": agg["total_fields"],
                "conflict_fields": agg["conflict_fields"],
                "consensus_rate": round(1.0 - (agg["conflict_fields"] / tf), 4),
                "vote_dist": dict(sorted(agg["vote_dist"].items())),
            }
        )

    leaderboard = [
        {
            "batch": b,
            "pages_voted": int(cnt),
            "avg_agreement_with_consensus": round(tot / max(1, cnt), 4),
        }
        for b, (tot, cnt) in sorted(
            model_totals.items(),
            key=lambda kv: -(kv[1][0] / max(1, kv[1][1])),
        )
    ]

    summary = {
        "batches": [{"name": b, "path": str(p)} for b, p in batch_specs],
        "out_root": str(out_root),
        "total_files": total_tasks,
        "total_ok_records": sum(x["ok_records"] for x in levels_summary),
        "total_error_records": sum(x["error_records"] for x in levels_summary),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "levels": levels_summary,
        "batch_leaderboard": leaderboard,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "sams_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_root / "sams_report.md").write_text(
        render_sams_markdown(summary), encoding="utf-8"
    )
    return summary


def render_sams_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Samrøyst-rapport på tvers av batch0, batch1, batch2 og batch4",
        "",
        f"- Målmappe: `{summary['out_root']}/komm/<knr>/<level>.jsonl`",
        f"- Totalt kommunefiler: **{summary['total_files']:,}**",
        f"- Totalt samrøyst-oppslag: **{summary['total_ok_records']:,}** OK, **{summary['total_error_records']:,}** feil",
        f"- Tid brukt: **{summary['elapsed_seconds']}s**",
        "",
        "## Per skjematype",
        "",
        "| Nivå | Kommunar | OK | Feil | Felt-samsvar | Røystefordeling (antal batchar) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for lv in summary["levels"]:
        vd = ", ".join(f"{k}:{v:,}" for k, v in lv["vote_dist"].items())
        lines.append(
            f"| `{lv['level']}` | {lv['municipalities']} | {lv['ok_records']:,} | "
            f"{lv['error_records']:,} | **{lv['consensus_rate'] * 100:.2f}%** | {vd} |"
        )
    lines.extend(
        [
            "",
            "## Samsvar per batch mot samrøyst-fasiten",
            "",
            "| Batch | Sider røysta på | Snitt samsvar |",
            "|---|---:|---:|",
        ]
    )
    for row in summary["batch_leaderboard"]:
        lines.append(
            f"| `{row['batch']}` | {row['pages_voted']:,} | **{row['avg_agreement_with_consensus'] * 100:.2f}%** |"
        )
    return "\n".join(lines) + "\n"


def add_merge_batches_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--batch",
        action="append",
        default=[],
        help="Batch-spesifikasjon `namn:sti` (i prioritert rekkjefølgje). Standard: batch4, batch1, batch2, batch0.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_SAMS_OUT,
        help=f"Målrot for sams-resultat (standard: {DEFAULT_SAMS_OUT}).",
    )
    parser.add_argument("--levels", nargs="*", default=None)
    parser.add_argument("--knr", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=None)


def cmd_merge_batches(args: argparse.Namespace) -> int:
    raw_specs = args.batch or list(DEFAULT_BATCH_SPECS)
    specs = [parse_batch_spec(s) for s in raw_specs]
    summary = merge_batches_to_sams(
        specs,
        args.out_root,
        levels=args.levels,
        knrs=args.knr,
        workers=args.workers,
    )
    print("\n" + render_sams_markdown(summary))
    return 0

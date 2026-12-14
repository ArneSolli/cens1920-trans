"""Samrøyst-motor (consensus) for å samanlikne 3+ modelltranskripsjonar felt for felt.

Støttar:
- Normalisert røysting (handterer store/små bokstavar, tal som streng/int, ja/nei/bool, punktum)
- Einigheit (3/3), fleirtal (2/3), nær-fleirtal (fuzzy >= 0.85, t.d. 'Tjenestepike' vs 'Tjenestepige')
  og konflikt (1/1/1) med automatisk medoid-val + utsending til review_queue.jsonl
- Rekursiv røysting over både flate felt, nøsta objekt (side_1/side_4) og tabell-lister
- Modell-rangering (kor ofte kvar enkelt modell er einig med samrøyst-fasiten)
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_YES_TOKENS = frozenset({"ja", "yes", "true"})
_NO_TOKENS = frozenset({"nei", "no", "false"})
_ROW_ID_KEYS = ("nr", "rad_nr", "krets_nr", "husholdning_nr", "husliste_nr", "personseddel_nr", "lopenr")


def normalize_for_vote(value: Any) -> str | None:
    """Normaliser ein skalar verdi for røystesamanlikning (utan å øydelegge originalforma)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "__yes__" if value else "__no__"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)
    text = str(value).strip()
    if not text:
        return None
    compact = re.sub(r"\s+", " ", text)
    stripped = compact.rstrip(".,;:").strip()
    low = stripped.lower()
    if low in _YES_TOKENS:
        return "__yes__"
    if low in _NO_TOKENS:
        return "__no__"
    return low


def _string_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def _pick_representative(
    raw_items: list[tuple[str, Any]],
    priority_rank: dict[str, int],
) -> Any:
    """Vel beste originale representasjon blant normalisert-like kandidatar."""
    if not raw_items:
        return None
    # Dersom alle er bool, returner bool; elles føretrekk den hyppigaste (bryt likskap med modellprioritet)
    counts: Counter[str] = Counter()
    by_repr: dict[str, tuple[int, Any]] = {}
    for model_label, raw_val in raw_items:
        key = json.dumps(raw_val, ensure_ascii=False, sort_keys=True)
        counts[key] += 1
        rank = priority_rank.get(model_label, 999)
        if key not in by_repr or rank < by_repr[key][0]:
            by_repr[key] = (rank, raw_val)
    best_key = sorted(
        counts.keys(),
        key=lambda k: (-counts[k], by_repr[k][0]),
    )[0]
    return by_repr[best_key][1]


def vote_scalar(
    model_values: list[tuple[str, Any]],
    *,
    priority_rank: dict[str, int] | None = None,
    fuzzy_threshold: float = 0.85,
) -> dict[str, Any]:
    """Røyst over éin enkelt skalar bladverdi frå N modellar."""
    prio = priority_rank or {}
    total = len(model_values)
    votes_map = {m: v for m, v in model_values}

    if total == 0:
        return {
            "value": None,
            "status": "empty",
            "winning_count": 0,
            "total_votes": 0,
            "confidence": 0.0,
            "needs_review": True,
            "agreed_models": [],
            "votes": votes_map,
        }

    if total == 1:
        m, v = model_values[0]
        return {
            "value": v,
            "status": "single",
            "winning_count": 1,
            "total_votes": 1,
            "confidence": 1.0,
            "needs_review": False,
            "agreed_models": [m],
            "votes": votes_map,
        }

    # Grupper etter normalisert nøkkel
    buckets: dict[str | None, list[tuple[str, Any]]] = {}
    for m, v in model_values:
        norm = normalize_for_vote(v)
        buckets.setdefault(norm, []).append((m, v))

    ranked = sorted(
        buckets.items(),
        key=lambda kv: (
            -len(kv[1]),
            1 if kv[0] is None else 0,  # ved likt tal røyster, føretrekk utfylt framfor null
            min(prio.get(m, 999) for m, _ in kv[1]),
        ),
    )

    top_norm, top_items = ranked[0]
    top_count = len(top_items)

    # 1. Full einigheit (t.d. 3/3)
    if top_count == total:
        return {
            "value": _pick_representative(top_items, prio),
            "status": "unanimous",
            "winning_count": top_count,
            "total_votes": total,
            "confidence": 1.0,
            "needs_review": False,
            "agreed_models": [m for m, _ in top_items],
            "votes": votes_map,
        }

    # 2. Fleirtal (t.d. 2/3, eller >=2 og klart størst)
    second_count = len(ranked[1][1]) if len(ranked) > 1 else 0
    if top_count >= 2 and top_count > second_count:
        return {
            "value": _pick_representative(top_items, prio),
            "status": "majority",
            "winning_count": top_count,
            "total_votes": total,
            "confidence": round(top_count / total, 4),
            "needs_review": False,
            "agreed_models": [m for m, _ in top_items],
            "votes": votes_map,
        }

    # 3. Nær-fleirtal (fuzzy) for ikkje-tomme strengar (t.d. 'Tjenestepike' vs 'Tjenestepige')
    non_null = [(m, v, normalize_for_vote(v)) for m, v in model_values]
    non_null_str = [
        (m, v, n) for m, v, n in non_null if isinstance(n, str) and not n.startswith("__")
    ]
    if len(non_null_str) >= 2:
        best_cluster: list[tuple[str, Any, str]] = []
        for i, item_i in enumerate(non_null_str):
            cluster = [item_i]
            for j, item_j in enumerate(non_null_str):
                if i != j and _string_similarity(item_i[2], item_j[2]) >= fuzzy_threshold:
                    cluster.append(item_j)
            if len(cluster) > len(best_cluster):
                best_cluster = cluster
        if len(best_cluster) >= 2:
            rep_items = [(m, v) for m, v, _ in best_cluster]
            return {
                "value": _pick_representative(rep_items, prio),
                "status": "fuzzy_majority",
                "winning_count": len(best_cluster),
                "total_votes": total,
                "confidence": round((len(best_cluster) / total) * 0.9, 4),
                "needs_review": False,
                "agreed_models": [m for m, _, _ in best_cluster],
                "votes": votes_map,
            }

    # 4. Reell konflikt (t.d. 1/1/1-splitting): vel medoid (høgast snittlikskap til dei andre)
    if non_null_str:
        scored_candidates: list[tuple[float, int, str, Any]] = []
        for idx, (m, v, n) in enumerate(non_null_str):
            if len(non_null_str) > 1:
                avg_sim = sum(
                    _string_similarity(n, other_n)
                    for j, (_, _, other_n) in enumerate(non_null_str)
                    if j != idx
                ) / (len(non_null_str) - 1)
            else:
                avg_sim = 0.0
            scored_candidates.append((-avg_sim, prio.get(m, 999), m, v))
        scored_candidates.sort()
        _, _, best_m, best_v = scored_candidates[0]
        chosen_val = best_v
        agreed = [best_m]
    else:
        chosen_val = _pick_representative(top_items, prio)
        agreed = [m for m, _ in top_items]

    return {
        "value": chosen_val,
        "status": "conflict",
        "winning_count": 1,
        "total_votes": total,
        "confidence": round(1.0 / total, 4),
        "needs_review": True,
        "agreed_models": [],
        "votes": votes_map,
    }


def _vote_primitive_list(
    model_lists: list[tuple[str, list[Any]]],
    *,
    priority_rank: dict[str, int],
) -> dict[str, Any]:
    """Røyst over mengde-baserte lister (t.d. q10a_helse_tilstand)."""
    total = len(model_lists)
    votes_map = {m: lst for m, lst in model_lists}
    norm_sets = [
        (m, frozenset(n for item in lst if (n := normalize_for_vote(item)) is not None))
        for m, lst in model_lists
    ]
    if len({s for _, s in norm_sets}) == 1:
        chosen = model_lists[0][1]
        return {
            "value": chosen,
            "status": "unanimous",
            "winning_count": total,
            "total_votes": total,
            "confidence": 1.0,
            "needs_review": False,
            "agreed_models": [m for m, _ in model_lists],
            "votes": votes_map,
        }

    # Inkluder element som minst ceil(total/2) modellar fann
    threshold = max(1, (total + 1) // 2)
    item_votes: dict[str, list[tuple[str, Any]]] = {}
    for m, lst in model_lists:
        seen_in_model: set[str] = set()
        for item in lst:
            n = normalize_for_vote(item)
            if n is None or n in seen_in_model:
                continue
            seen_in_model.add(n)
            item_votes.setdefault(n, []).append((m, item))

    chosen_items = [
        _pick_representative(entries, priority_rank)
        for _norm, entries in sorted(item_votes.items())
        if len(entries) >= threshold
    ]
    chosen_norm_set = frozenset(n for n, entries in item_votes.items() if len(entries) >= threshold)
    agreed = [m for m, s in norm_sets if s == chosen_norm_set]
    has_majority = len(agreed) >= threshold
    return {
        "value": chosen_items,
        "status": "majority" if has_majority else "conflict",
        "winning_count": len(agreed),
        "total_votes": total,
        "confidence": round(len(agreed) / max(1, total), 4),
        "needs_review": not has_majority,
        "agreed_models": agreed,
        "votes": votes_map,
    }


def _vote_structure(
    path: str,
    model_values: list[tuple[str, Any]],
    *,
    priority_rank: dict[str, int],
    stats: dict[str, int],
    conflicts: dict[str, dict[str, Any]],
    model_hits: dict[str, int],
) -> Any:
    """Rekursiv felt-for-felt-røysting over dict, lister og skalarar."""
    dict_items = [(m, v) for m, v in model_values if isinstance(v, dict)]
    if dict_items and len(dict_items) >= (len(model_values) + 1) // 2:
        all_keys: list[str] = []
        seen: set[str] = set()
        for _, d in dict_items:
            for k in d.keys():
                if k not in seen:
                    seen.add(k)
                    all_keys.append(k)
        merged: dict[str, Any] = {}
        for k in all_keys:
            child_path = f"{path}.{k}" if path else k
            child_vals = [(m, d.get(k)) for m, d in dict_items]
            merged[k] = _vote_structure(
                child_path,
                child_vals,
                priority_rank=priority_rank,
                stats=stats,
                conflicts=conflicts,
                model_hits=model_hits,
            )
        return merged

    list_items = [(m, v) for m, v in model_values if isinstance(v, list)]
    if list_items and len(list_items) >= (len(model_values) + 1) // 2:
        has_dict_rows = any(
            isinstance(elem, dict) for _, lst in list_items for elem in lst
        )
        if not has_dict_rows:
            res = _vote_primitive_list(list_items, priority_rank=priority_rank)
            stats["total_fields"] += 1
            stats[res["status"]] = stats.get(res["status"], 0) + 1
            for m in res["agreed_models"]:
                model_hits[m] = model_hits.get(m, 0) + 1
            if res["needs_review"]:
                conflicts[path or "list"] = {
                    "chosen": res["value"],
                    "votes": res["votes"],
                }
            return res["value"]

        # Tabell-liste av dict-rader: juster på radlengd (fleirtalslengd) og røyst rad for rad
        lengths = [len(lst) for _, lst in list_items]
        len_counts = Counter(lengths)
        target_len = len_counts.most_common(1)[0][0]
        if len(len_counts) > 1:
            conflicts[f"{path}._row_count"] = {
                "chosen": target_len,
                "votes": {m: len(lst) for m, lst in list_items},
            }
        merged_rows: list[Any] = []
        for idx in range(target_len):
            row_vals = [
                (m, lst[idx]) for m, lst in list_items if idx < len(lst) and isinstance(lst[idx], dict)
            ]
            if not row_vals:
                continue
            merged_rows.append(
                _vote_structure(
                    f"{path}[{idx}]",
                    row_vals,
                    priority_rank=priority_rank,
                    stats=stats,
                    conflicts=conflicts,
                    model_hits=model_hits,
                )
            )
        return merged_rows

    # Bladfelt (skalar)
    res = vote_scalar(model_values, priority_rank=priority_rank)
    stats["total_fields"] += 1
    stats[res["status"]] = stats.get(res["status"], 0) + 1
    for m in res["agreed_models"]:
        model_hits[m] = model_hits.get(m, 0) + 1
    if res["needs_review"]:
        conflicts[path or "value"] = {
            "chosen": res["value"],
            "votes": res["votes"],
        }
    return res["value"]


def build_image_consensus(
    records: list[dict[str, Any]],
    *,
    model_priority: list[str] | None = None,
) -> dict[str, Any]:
    """Bygg samrøyst-transkripsjon for eitt enkelt bilete frå 1..M modellresultat."""
    if not records:
        raise ValueError("Kan ikkje byggje samrøyst frå tom resultatliste.")

    prio_rank = {m: i for i, m in enumerate(model_priority or [])}
    first = records[0]
    job_key = str(first.get("job_key") or first.get("image") or "")
    knr = str(first.get("knr") or "")
    level = str(first.get("level") or "")
    image = str(first.get("image") or "")

    # Dedupliser per modell (siste post vinn om resume hadde gjenforsøk)
    by_model: dict[str, dict[str, Any]] = {}
    for rec in records:
        mlabel = str(
            rec.get("target_label") or f"{rec.get('provider', '?')}:{rec.get('model', '?')}"
        )
        by_model[mlabel] = rec

    deduped = list(by_model.items())
    ok_recs = [(m, r) for m, r in deduped if r.get("status") == "ok"]
    excl_recs = [(m, r) for m, r in deduped if r.get("status") == "excluded"]
    err_recs = [(m, r) for m, r in deduped if r.get("status") not in {"ok", "excluded"}]

    # Dersom fleirtalet (eller prefilteret) ekskluderte biletet
    if excl_recs and len(excl_recs) >= len(ok_recs):
        sample_excl = excl_recs[0][1]
        return {
            "job_key": job_key,
            "image": image,
            "knr": knr,
            "level": level,
            "status": "excluded",
            "sidetype": (sample_excl.get("transcription") or {}).get("sidetype", "ukjent"),
            "ekskluder": True,
            "votes_total": len(deduped),
            "votes_ok": len(ok_recs),
            "votes_excluded": len(excl_recs),
            "models_used": [m for m, _ in deduped],
            "consensus_data": None,
            "agreement_score": 1.0,
            "needs_review": False,
            "conflicts": {},
            "merknader": (sample_excl.get("transcription") or {}).get("merknader"),
        }

    if not ok_recs:
        return {
            "job_key": job_key,
            "image": image,
            "knr": knr,
            "level": level,
            "status": "error",
            "ekskluder": False,
            "votes_total": len(deduped),
            "votes_ok": 0,
            "votes_error": len(err_recs),
            "models_used": [m for m, _ in deduped],
            "consensus_data": None,
            "agreement_score": 0.0,
            "needs_review": True,
            "conflicts": {"_error": {"chosen": None, "votes": {m: r.get("error") for m, r in err_recs}}},
        }

    # Vel fleirtals-(template_id, oppslag) dersom modellane avvik
    t_opp_counts: Counter[tuple[str | None, str | None]] = Counter(
        (r.get("template_id"), r.get("oppslag")) for _, r in ok_recs
    )
    winning_tid, winning_opp = t_opp_counts.most_common(1)[0][0]
    aligned = [
        (m, r)
        for m, r in ok_recs
        if r.get("template_id") == winning_tid and r.get("oppslag") == winning_opp
    ]

    data_votes = [
        (m, (r.get("transcription") or {}).get("data"))
        for m, r in aligned
        if isinstance((r.get("transcription") or {}).get("data"), dict)
    ]

    stats: dict[str, int] = {
        "total_fields": 0,
        "unanimous": 0,
        "majority": 0,
        "fuzzy_majority": 0,
        "conflict": 0,
        "single": 0,
    }
    conflicts: dict[str, dict[str, Any]] = {}
    model_hits: dict[str, int] = {m: 0 for m, _ in data_votes}

    consensus_data = _vote_structure(
        "",
        data_votes,
        priority_rank=prio_rank,
        stats=stats,
        conflicts=conflicts,
        model_hits=model_hits,
    )

    total_f = max(1, stats["total_fields"])
    agreed_f = stats["unanimous"] + stats["majority"] + stats["fuzzy_majority"] + stats["single"]
    agreement_score = round(agreed_f / total_f, 4)

    model_agreement = {
        m: round(hits / total_f, 4) for m, hits in sorted(model_hits.items())
    }

    return {
        "job_key": job_key,
        "image": image,
        "knr": knr,
        "level": level,
        "template_id": winning_tid,
        "oppslag": winning_opp,
        "status": "ok",
        "sidetype": (aligned[0][1].get("transcription") or {}).get("sidetype", "skjema"),
        "ekskluder": False,
        "votes_total": len(deduped),
        "votes_ok": len(ok_recs),
        "votes_used": len(data_votes),
        "models_used": [m for m, _ in data_votes],
        "consensus_data": consensus_data,
        "field_stats": stats,
        "agreement_score": agreement_score,
        "needs_review": bool(conflicts) or len(data_votes) < 2,
        "conflict_count": len(conflicts),
        "conflicts": conflicts,
        "model_agreement": model_agreement,
    }


def load_vote_records(source_path: Path) -> list[dict[str, Any]]:
    """Last modellresultat frå éi votes.jsonl-fil eller ei compare-mappe (*/results.jsonl)."""
    records: list[dict[str, Any]] = []
    if source_path.is_file():
        files = [source_path]
    elif source_path.is_dir():
        votes_file = source_path / "votes.jsonl"
        if votes_file.is_file():
            files = [votes_file]
        else:
            files = sorted(source_path.glob("*/results.jsonl"))
    else:
        raise FileNotFoundError(f"Fann ikkje kjelde for samrøyst: {source_path}")

    for path in files:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def build_ensemble_consensus(
    records: list[dict[str, Any]],
    *,
    out_dir: Path | None = None,
    model_priority: list[str] | None = None,
) -> dict[str, Any]:
    """Lag samrøyst for alle bilete i eit ensemble og skriv JSONL + review_queue + rapport."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        key = str(rec.get("job_key") or rec.get("image") or "")
        if key:
            grouped.setdefault(key, []).append(rec)

    consensus_items: list[dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        consensus_items.append(
            build_image_consensus(grouped[key], model_priority=model_priority)
        )

    ok_items = [c for c in consensus_items if c["status"] == "ok"]
    excl_items = [c for c in consensus_items if c["status"] == "excluded"]
    err_items = [c for c in consensus_items if c["status"] == "error"]
    review_items = [c for c in consensus_items if c["needs_review"]]

    total_fields = sum(c["field_stats"]["total_fields"] for c in ok_items)
    unanimous_fields = sum(c["field_stats"]["unanimous"] for c in ok_items)
    majority_fields = sum(c["field_stats"]["majority"] for c in ok_items)
    fuzzy_fields = sum(c["field_stats"]["fuzzy_majority"] for c in ok_items)
    conflict_fields = sum(c["field_stats"]["conflict"] for c in ok_items)

    # Kor ofte kvar enkelt modell er einig med samrøyst-fasiten
    model_totals: dict[str, list[float]] = {}
    for c in ok_items:
        for m, agr in (c.get("model_agreement") or {}).items():
            model_totals.setdefault(m, []).append(agr)

    model_leaderboard = [
        {
            "model": m,
            "pages_voted": len(vals),
            "avg_agreement_with_consensus": round(sum(vals) / len(vals), 4),
        }
        for m, vals in sorted(
            model_totals.items(),
            key=lambda kv: -(sum(kv[1]) / max(1, len(kv[1]))),
        )
    ]

    summary = {
        "total_images": len(consensus_items),
        "ok_images": len(ok_items),
        "excluded_images": len(excl_items),
        "error_images": len(err_items),
        "review_queue_images": len(review_items),
        "total_fields": total_fields,
        "unanimous_fields": unanimous_fields,
        "majority_fields": majority_fields,
        "fuzzy_majority_fields": fuzzy_fields,
        "conflict_fields": conflict_fields,
        "overall_consensus_rate": (
            round((unanimous_fields + majority_fields + fuzzy_fields) / total_fields, 4)
            if total_fields
            else 0.0
        ),
        "model_leaderboard": model_leaderboard,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        cons_path = out_dir / "consensus.jsonl"
        rev_path = out_dir / "review_queue.jsonl"
        by_knr_dir = out_dir / "by_knr"

        with cons_path.open("w", encoding="utf-8") as cfh, rev_path.open("w", encoding="utf-8") as rfh:
            knr_buffers: dict[tuple[str, str], list[str]] = {}
            for item in consensus_items:
                line = json.dumps(item, ensure_ascii=False) + "\n"
                cfh.write(line)
                if item["needs_review"]:
                    rfh.write(line)
                knr_buffers.setdefault((item["knr"], item["level"]), []).append(line)

            for (knr, lvl), lines in knr_buffers.items():
                if not knr:
                    continue
                target = by_knr_dir / knr / f"{lvl}.consensus.jsonl"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("".join(lines), encoding="utf-8")

        summary["consensus_jsonl"] = str(cons_path)
        summary["review_queue_jsonl"] = str(rev_path)
        (out_dir / "ensemble_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "ensemble_report.md").write_text(
            render_consensus_markdown(summary, consensus_items), encoding="utf-8"
        )

    return {"summary": summary, "items": consensus_items}


def render_consensus_markdown(
    summary: dict[str, Any],
    items: list[dict[str, Any]],
) -> str:
    """Lag leseleg Markdown-rapport for samrøyst-resultatet."""
    tot_f = max(1, summary["total_fields"])
    lines = [
        "# Samrøyst-rapport – Folketellinga 1920",
        "",
        f"- Totalt bilete: **{summary['total_images']}** "
        f"(OK: **{summary['ok_images']}**, ekskludert: **{summary['excluded_images']}**, feil: **{summary['error_images']}**)",
        f"- Bilete flagga til gjennomsyn (`review_queue.jsonl`): **{summary['review_queue_images']}**",
        f"- Felt-samsvar totalt: **{summary['overall_consensus_rate'] * 100:.1f}%** "
        f"(einig: {summary['unanimous_fields']}, fleirtal: {summary['majority_fields']}, "
        f"nær-fleirtal: {summary['fuzzy_majority_fields']}, konflikt: **{summary['conflict_fields']}** av {summary['total_fields']})",
        "",
        "## Modell-rangering (samsvar med samrøyst-fasiten)",
        "",
        "| Modell | Sider røysta på | Snitt samsvar med samrøyst |",
        "|---|---:|---:|",
    ]
    for row in summary["model_leaderboard"]:
        lines.append(
            f"| `{row['model']}` | {row['pages_voted']} | **{row['avg_agreement_with_consensus'] * 100:.1f}%** |"
        )

    conflicted = [c for c in items if c.get("conflicts")]
    if conflicted:
        lines.extend(["", "## Døme på felt-konfliktar (1/1/1-splitting)", ""])
        for item in conflicted[:10]:
            lines.append(
                f"### `{item['job_key']}` ({item.get('template_id')}:{item.get('oppslag')}, "
                f"samsvar {item['agreement_score'] * 100:.0f}%)"
            )
            for fpath, detail in list(item["conflicts"].items())[:8]:
                votes_str = " | ".join(f"`{m}`: {v!r}" for m, v in detail["votes"].items())
                lines.append(f"- **{fpath}** -> valt `{detail['chosen']!r}` ({votes_str})")
            lines.append("")

    return "\n".join(lines) + "\n"


def add_consensus_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "source",
        type=Path,
        help="Sti til votes.jsonl, ei ensemble-mappe eller ei compare-mappe.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Målmappe for consensus.jsonl, review_queue.jsonl og rapport (standard: same mappe som source).",
    )


def cmd_consensus(args: argparse.Namespace) -> int:
    records = load_vote_records(args.source)
    if not records:
        print(f"Ingen resultat funne i {args.source}", file=sys.stderr)
        return 1
    out_dir = args.out_dir or (args.source if args.source.is_dir() else args.source.parent)
    res = build_ensemble_consensus(records, out_dir=out_dir)
    print(render_consensus_markdown(res["summary"], res["items"]))
    print(f"Lagra samrøyst til {out_dir / 'consensus.jsonl'} og {out_dir / 'ensemble_report.md'}")
    return 0

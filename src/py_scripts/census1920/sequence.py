"""Del A: Sekvens- og paringskontroll for 2-sidige 1920-skjema (hus, hushald, person).

Kontrollerer sortert bildesekvens etter at skilleark, filmplakatar, arkivnotat og blanke sider er
skilde ut, og skil tydeleg mellom:
- Harde sekvensbrot: manglande makkar-side (orphan_first / orphan_second / trailing_orphan_first)
  eller ulik skjematype i blanda mappe (template_mismatch).
- Mjuke diagnostiske varsel: URN-hopp > 1 innan par (urn_gap_gt_1), geometri-avvik
  (geometry_drift), papirtone-skifte (paper_drift) eller låg klassifikator-tryggleik (needs_review).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# Nivå som fysisk består av nøyaktig 2 bilete per skjema: (første_oppslag, andre_oppslag)
PAIRED_LEVEL_OPPSLAG: dict[str, tuple[str, str]] = {
    "03husliste": ("oppslag_4_1", "oppslag_2_3"),
    "04hushaldsliste": ("oppslag_4_1", "oppslag_2_3"),
    "04husoghushald": ("oppslag_4_1", "oppslag_2_3"),
    "03_04_by_blanda": ("oppslag_4_1", "oppslag_2_3"),
    "05personseddel": ("side_1", "side_2"),
}

DIVIDER_SIDETYPER = frozenset({"skilleark", "filmplakat", "arkivnotat"})

_DA_URN_RE = re.compile(r"(f[st])(\d{8,})", re.IGNORECASE)
_FALLBACK_INT_RE = re.compile(r"(\d+)")


def extract_urn_id(path_or_name: str) -> tuple[str, int | None, str]:
    """Trekk ut (prefiks, heiltal, filnamn) frå Digitalarkivet-filnamn (t.d. fs10171711152326)."""
    name = Path(path_or_name).name
    m = _DA_URN_RE.search(name)
    if m:
        return m.group(1).lower(), int(m.group(2)), name
    nums = _FALLBACK_INT_RE.findall(name)
    if nums:
        return "", int(nums[-1]), name
    return "", None, name


def urn_sort_key(record: dict[str, Any]) -> tuple[str, int, str]:
    """Sorteringsnøkkel for stabil sekvenssortering på URN-nummer."""
    ref = str(record.get("image") or record.get("job_key") or "")
    prefix, num, name = extract_urn_id(ref)
    return (prefix, num if num is not None else -1, name)


def _check_pair_soft_warnings(
    a: dict[str, Any],
    b: dict[str, Any],
    *,
    excluded_between: list[str],
    aspect_tol: float = 0.12,
    size_ratio_tol: float = 1.20,
    luma_tol: float = 25.0,
    warmth_tol: float = 12.0,
) -> tuple[list[str], int | None]:
    """Berekn mjuke varsel + URN-differanse for eit gyldig par (side_a, side_b)."""
    warnings: list[str] = []

    pref_a, num_a, _ = extract_urn_id(str(a.get("image") or a.get("job_key") or ""))
    pref_b, num_b, _ = extract_urn_id(str(b.get("image") or b.get("job_key") or ""))
    urn_diff: int | None = None
    if num_a is not None and num_b is not None and pref_a == pref_b:
        urn_diff = num_b - num_a
        if urn_diff != 1:
            warnings.append(f"urn_gap:{urn_diff}")
    elif pref_a != pref_b:
        warnings.append(f"urn_prefix_change:{pref_a}->{pref_b}")

    if excluded_between:
        warnings.append(f"excluded_between:{','.join(excluded_between)}")

    ga = a.get("geometry") or {}
    gb = b.get("geometry") or {}
    wa, ha = int(ga.get("width") or 0), int(ga.get("height") or 0)
    wb, hb = int(gb.get("width") or 0), int(gb.get("height") or 0)
    if wa > 0 and wb > 0 and ha > 0 and hb > 0:
        ar_a = float(ga.get("aspect_ratio") or (wa / ha))
        ar_b = float(gb.get("aspect_ratio") or (wb / hb))
        w_ratio = max(wa, wb) / min(wa, wb)
        h_ratio = max(ha, hb) / min(ha, hb)
        if abs(ar_a - ar_b) > aspect_tol or w_ratio > size_ratio_tol or h_ratio > size_ratio_tol:
            warnings.append(f"geometry_drift:{wa}x{ha}_vs_{wb}x{hb}")

    la, lb = a.get("paper_luma"), b.get("paper_luma")
    wa_tone, wb_tone = a.get("paper_warmth"), b.get("paper_warmth")
    if isinstance(la, (int, float)) and isinstance(lb, (int, float)):
        if abs(la - lb) > luma_tol:
            warnings.append(f"paper_luma_drift:{la:.0f}->{lb:.0f}")
    if isinstance(wa_tone, (int, float)) and isinstance(wb_tone, (int, float)):
        if abs(wa_tone - wb_tone) > warmth_tol:
            warnings.append(f"paper_warmth_drift:{wa_tone:.1f}->{wb_tone:.1f}")

    if a.get("needs_review") or b.get("needs_review"):
        warnings.append("classifier_needs_review")

    return warnings, urn_diff


def validate_folder_sequence(
    records: list[dict[str, Any]],
    *,
    knr: str,
    level: str,
    source_folder: str,
) -> dict[str, Any]:
    """Analyser sekvens og paring for éi mappe med 2-sidige skjema (hus, hushald, person)."""
    if level not in PAIRED_LEVEL_OPPSLAG:
        raise ValueError(f"Nivå '{level}' er ikkje eit 2-sidig par-skjema.")

    first_opp, second_opp = PAIRED_LEVEL_OPPSLAG[level]
    ordered = sorted(records, key=urn_sort_key)

    pairs: list[dict[str, Any]] = []
    hard_anomalies: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    urn_diff_hist: dict[str, int] = {}
    soft_warning_counts: dict[str, int] = {}

    seg_idx = 0
    seg_divider: str | None = None
    seg_form_count = 0
    seg_first_oppslag: str | None = None
    pending_first: dict[str, Any] | None = None
    excluded_since_first: list[str] = []
    excluded_total = 0
    divider_count = 0
    total_form_images = 0

    def _close_segment() -> None:
        nonlocal pending_first, excluded_since_first, seg_form_count, seg_first_oppslag
        if pending_first is not None:
            hard_anomalies.append(
                {
                    "type": "trailing_orphan_first",
                    "knr": knr,
                    "level": level,
                    "source_folder": source_folder,
                    "segment": seg_idx,
                    "job_key": pending_first["job_key"],
                    "oppslag": pending_first.get("oppslag"),
                    "excluded_after": list(excluded_since_first),
                    "reason": (
                        f"Segmentet enda på {first_opp} utan påfølgjande {second_opp}"
                        + (f" (ekskluderte etterpå: {excluded_since_first})" if excluded_since_first else "")
                    ),
                }
            )
            pending_first = None
            excluded_since_first = []
        if seg_form_count > 0 or seg_divider is not None:
            segments.append(
                {
                    "segment": seg_idx,
                    "divider_key": seg_divider,
                    "form_images": seg_form_count,
                    "odd_count": (seg_form_count % 2) == 1,
                    "first_oppslag": seg_first_oppslag,
                    "starts_wrong": seg_first_oppslag is not None and seg_first_oppslag != first_opp,
                }
            )
        seg_form_count = 0
        seg_first_oppslag = None

    for rec in ordered:
        sidetype = str(rec.get("sidetype") or "ukjent")
        ekskluder = bool(rec.get("ekskluder"))

        if ekskluder:
            excluded_total += 1
            if sidetype in DIVIDER_SIDETYPER:
                divider_count += 1
                _close_segment()
                seg_idx += 1
                seg_divider = str(rec.get("job_key"))
            else:
                # T.d. blank side: bryt ikkje segmentet, men noter om ho kom midt i eit ufullført par
                if pending_first is not None:
                    excluded_since_first.append(f"{sidetype}:{Path(str(rec.get('job_key'))).name}")
            continue

        total_form_images += 1
        seg_form_count += 1
        oppslag = rec.get("oppslag")
        if seg_first_oppslag is None:
            seg_first_oppslag = str(oppslag)

        if oppslag == first_opp:
            if pending_first is not None:
                hard_anomalies.append(
                    {
                        "type": "orphan_first",
                        "knr": knr,
                        "level": level,
                        "source_folder": source_folder,
                        "segment": seg_idx,
                        "job_key": pending_first["job_key"],
                        "next_job_key": rec["job_key"],
                        "oppslag": first_opp,
                        "excluded_between": list(excluded_since_first),
                        "reason": (
                            f"To {first_opp} på rad (manglar {second_opp} etter {Path(pending_first['job_key']).name})"
                        ),
                    }
                )
            pending_first = rec
            excluded_since_first = []

        elif oppslag == second_opp:
            if pending_first is None:
                hard_anomalies.append(
                    {
                        "type": "orphan_second",
                        "knr": knr,
                        "level": level,
                        "source_folder": source_folder,
                        "segment": seg_idx,
                        "job_key": rec["job_key"],
                        "oppslag": second_opp,
                        "reason": f"Fekk {second_opp} utan føregåande {first_opp}",
                    }
                )
            else:
                warnings, urn_diff = _check_pair_soft_warnings(
                    pending_first,
                    rec,
                    excluded_between=excluded_since_first,
                )
                if urn_diff is not None:
                    key_d = str(urn_diff) if urn_diff <= 10 else ">10"
                    urn_diff_hist[key_d] = urn_diff_hist.get(key_d, 0) + 1

                template_mismatch = (
                    pending_first.get("template_id") != rec.get("template_id")
                )
                if template_mismatch:
                    hard_anomalies.append(
                        {
                            "type": "template_mismatch",
                            "knr": knr,
                            "level": level,
                            "source_folder": source_folder,
                            "segment": seg_idx,
                            "side_a_key": pending_first["job_key"],
                            "side_b_key": rec["job_key"],
                            "side_a_template": pending_first.get("template_id"),
                            "side_b_template": rec.get("template_id"),
                            "reason": (
                                f"Ulik skjematype i paret: {pending_first.get('template_id')} "
                                f"vs {rec.get('template_id')}"
                            ),
                        }
                    )

                for w in warnings:
                    tag = w.split(":", 1)[0]
                    soft_warning_counts[tag] = soft_warning_counts.get(tag, 0) + 1

                pairs.append(
                    {
                        "pair_id": f"{knr}/{source_folder}#{len(pairs) + 1:05d}",
                        "knr": knr,
                        "level": level,
                        "source_folder": source_folder,
                        "segment": seg_idx,
                        "template_id": pending_first.get("template_id"),
                        "side_a_key": pending_first["job_key"],
                        "side_b_key": rec["job_key"],
                        "side_a_image": pending_first.get("image"),
                        "side_b_image": rec.get("image"),
                        "side_a_oppslag": pending_first.get("oppslag"),
                        "side_b_oppslag": rec.get("oppslag"),
                        "har_17ab": rec.get("har_17ab"),
                        "urn_diff": urn_diff,
                        "template_mismatch": template_mismatch,
                        "soft_warnings": warnings,
                    }
                )
                pending_first = None
                excluded_since_first = []
        else:
            hard_anomalies.append(
                {
                    "type": "unexpected_oppslag",
                    "knr": knr,
                    "level": level,
                    "source_folder": source_folder,
                    "segment": seg_idx,
                    "job_key": rec["job_key"],
                    "oppslag": oppslag,
                    "reason": f"Uventa oppslag '{oppslag}' for {level} (forventa {first_opp}/{second_opp})",
                }
            )

    _close_segment()

    odd_segments = sum(1 for s in segments if s["odd_count"])
    wrong_start_segments = sum(1 for s in segments if s["starts_wrong"])
    clean_pairs = sum(1 for p in pairs if not p["soft_warnings"] and not p["template_mismatch"])

    return {
        "knr": knr,
        "level": level,
        "source_folder": source_folder,
        "expected_pair": [first_opp, second_opp],
        "total_images": len(ordered),
        "excluded_images": excluded_total,
        "dividers": divider_count,
        "form_images": total_form_images,
        "odd_folder_count": (total_form_images % 2) == 1,
        "segments_count": len(segments),
        "odd_segments": odd_segments,
        "wrong_start_segments": wrong_start_segments,
        "pairs_count": len(pairs),
        "clean_pairs": clean_pairs,
        "hard_anomaly_count": len(hard_anomalies),
        "soft_warning_counts": dict(sorted(soft_warning_counts.items())),
        "urn_diff_hist": dict(sorted(urn_diff_hist.items())),
        "hard_anomalies": hard_anomalies,
        "pairs": pairs,
    }


def validate_classification_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Køyr Del A-sekvenskontroll på alle par-nivå i ei liste med klassifiseringsresultat."""
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for rec in records:
        lvl = str(rec.get("level") or "")
        if lvl not in PAIRED_LEVEL_OPPSLAG:
            continue
        knr = str(rec.get("knr") or "")
        folder = str(rec.get("source_folder") or lvl)
        grouped.setdefault((knr, lvl, folder), []).append(rec)

    folder_summaries: list[dict[str, Any]] = []
    all_pairs: list[dict[str, Any]] = []
    all_hard_anomalies: list[dict[str, Any]] = []
    total_urn_hist: dict[str, int] = {}
    total_soft_counts: dict[str, int] = {}
    hard_type_counts: dict[str, int] = {}

    for (knr, lvl, folder), recs in sorted(grouped.items()):
        res = validate_folder_sequence(recs, knr=knr, level=lvl, source_folder=folder)
        all_pairs.extend(res["pairs"])
        all_hard_anomalies.extend(res["hard_anomalies"])
        for k, v in res["urn_diff_hist"].items():
            total_urn_hist[k] = total_urn_hist.get(k, 0) + v
        for k, v in res["soft_warning_counts"].items():
            total_soft_counts[k] = total_soft_counts.get(k, 0) + v
        for an in res["hard_anomalies"]:
            t = str(an["type"])
            hard_type_counts[t] = hard_type_counts.get(t, 0) + 1

        summary_row = {k: v for k, v in res.items() if k not in {"pairs", "hard_anomalies"}}
        folder_summaries.append(summary_row)

    total_form_images = sum(f["form_images"] for f in folder_summaries)
    total_pairs = len(all_pairs)
    clean_pairs = sum(f["clean_pairs"] for f in folder_summaries)
    folders_with_hard = sum(1 for f in folder_summaries if f["hard_anomaly_count"] > 0)
    odd_folders = sum(1 for f in folder_summaries if f["odd_folder_count"])

    return {
        "paired_folders_checked": len(folder_summaries),
        "total_form_images": total_form_images,
        "total_pairs": total_pairs,
        "clean_pairs": clean_pairs,
        "folders_with_hard_anomalies": folders_with_hard,
        "odd_folders": odd_folders,
        "total_hard_anomalies": len(all_hard_anomalies),
        "hard_anomaly_types": dict(sorted(hard_type_counts.items())),
        "soft_warning_counts": dict(sorted(total_soft_counts.items())),
        "urn_diff_hist": dict(sorted(total_urn_hist.items())),
        "folders": folder_summaries,
        "hard_anomalies": all_hard_anomalies,
        "pairs": all_pairs,
    }


def render_sequence_markdown(report: dict[str, Any]) -> str:
    """Lag leseleg Markdown-rapport for Del A sekvens- og paringskontroll."""
    lines = [
        "# Sekvens- og paringskontroll (Del A – CPU)",
        "",
        f"- Par-mapper sjekka: **{report['paired_folders_checked']}**",
        f"- Skjemabilete (etter fjerning av skilleark/blanke/notat): **{report['total_form_images']}**",
        f"- Danna par: **{report['total_pairs']}** (heilt reine utan varsel: **{report['clean_pairs']}**)",
        f"- Mapper med oddetal skjemabilete: **{report['odd_folders']}**",
        f"- **Harde sekvensbrot totalt: {report['total_hard_anomalies']}** (fordelt på {report['folders_with_hard_anomalies']} mapper)",
        "",
        "## Harde sekvensbrot per type",
        "",
    ]
    if report["hard_anomaly_types"]:
        for k, v in report["hard_anomaly_types"].items():
            lines.append(f"- `{k}`: **{v}**")
    else:
        lines.append("- Ingen harde sekvensbrot funne!")

    lines.extend(["", "## Mjuke diagnostiske varsel (på elles gyldige par)", ""])
    if report["soft_warning_counts"]:
        for k, v in report["soft_warning_counts"].items():
            pct = (v / max(1, report["total_pairs"])) * 100.0
            lines.append(f"- `{k}`: **{v}** ({pct:.2f}% av para)")
    else:
        lines.append("- Ingen mjuke varsel!")

    lines.extend(["", "## URN-differanse innan kvart par (`urn_B - urn_A`)", ""])
    for k, v in report["urn_diff_hist"].items():
        pct = (v / max(1, report["total_pairs"])) * 100.0
        lines.append(f"- `diff = {k}`: **{v}** ({pct:.2f}%)")

    lines.extend(
        [
            "",
            "## Oversikt per mappe med avvik (eller oddetal)",
            "",
            "| Kommune | Nivå | Mappe | Skjema | Par | Oddetal | Harde brot | URN-gap | Geo-drift | Papir-drift |",
            "|---|---|---|---:|---:|:---:|---:|---:|---:|---:|",
        ]
    )
    flagged = [
        f
        for f in report["folders"]
        if f["hard_anomaly_count"] > 0 or f["odd_folder_count"] or f["soft_warning_counts"].get("urn_gap", 0) > 0
    ]
    for f in flagged:
        sw = f["soft_warning_counts"]
        lines.append(
            f"| `{f['knr']}` | `{f['level']}` | {f['source_folder']} | {f['form_images']} | "
            f"{f['pairs_count']} | {'JA' if f['odd_folder_count'] else 'nei'} | "
            f"**{f['hard_anomaly_count']}** | {sw.get('urn_gap', 0)} | "
            f"{sw.get('geometry_drift', 0)} | {sw.get('paper_luma_drift', 0) + sw.get('paper_warmth_drift', 0)} |"
        )
    if not flagged:
        lines.append("| — | — | Ingen mapper med avvik | 0 | 0 | nei | 0 | 0 | 0 | 0 |")

    return "\n".join(lines) + "\n"


def save_sequence_outputs(report: dict[str, Any], out_dir: Path) -> None:
    """Skriv pairs.jsonl, sequence_report.json og sequence_report.md til out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = out_dir / "pairs.jsonl"
    with pairs_path.open("w", encoding="utf-8") as fh:
        for pair in report["pairs"]:
            fh.write(json.dumps(pair, ensure_ascii=False) + "\n")

    compact = {k: v for k, v in report.items() if k != "pairs"}
    compact["pairs_jsonl"] = str(pairs_path)
    (out_dir / "sequence_report.json").write_text(
        json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "sequence_report.md").write_text(
        render_sequence_markdown(report), encoding="utf-8"
    )

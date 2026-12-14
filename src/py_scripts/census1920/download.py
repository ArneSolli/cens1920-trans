"""Nedlastar for skanna 1920-bilete frå Digitalarkivet via `og:image`-metatag."""

from __future__ import annotations

import argparse
import csv
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from py_scripts.census1920.taxonomy import normalize_knr, normalize_level

USER_AGENT = "py-scripts-census1920/0.1 (forskings- og transkriberingsverkstad)"


class _DigitalarkivetPageParser(HTMLParser):
    """Enkel HTML-parsar som finn `meta[property=og:image]` og eventuelt klausul-flagg."""

    def __init__(self) -> None:
        super().__init__()
        self.og_image: str | None = None
        self.klausulert: bool = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag.lower() == "meta":
            prop = attr_map.get("property", "").strip().lower()
            name = attr_map.get("name", "").strip().lower()
            if prop == "og:image" or name == "og:image":
                content = attr_map.get("content", "").strip()
                if content:
                    self.og_image = content
        elif tag.lower() == "button":
            classes = set(attr_map.get("class", "").split())
            if {"btn-link", "danger"}.issubset(classes):
                self.klausulert = True


@dataclass(frozen=True)
class PageMeta:
    """Metadata uttrekt frå ei visingsside på media.digitalarkivet.no."""

    view_url: str
    og_image_url: str | None
    klausulert: bool


def parse_digitalarkivet_html(html_text: str, *, view_url: str) -> PageMeta:
    """Trekk ut `og:image`-URL og klausul-status frå Digitalarkivet-HTML."""
    parser = _DigitalarkivetPageParser()
    parser.feed(html_text)
    return PageMeta(
        view_url=view_url,
        og_image_url=parser.og_image,
        klausulert=parser.klausulert,
    )


def filename_from_image_url(image_url: str) -> str:
    """Lag eit trygt lokalt filnamn frå Digitalarkivet sin URN/bilet-URL."""
    clean = image_url.split("?", 1)[0].rstrip("/")
    if ":" in clean:
        name = clean.rsplit(":", 1)[1]
    else:
        name = clean.rsplit("/", 1)[-1]
    name = name.strip() or "image.jpg"
    if not name.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")):
        name = f"{name}.jpg"
    return name


def _http_get_bytes(url: str, *, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_page_meta(view_url: str, *, timeout: float = 30.0) -> PageMeta:
    """Hent HTML for ei Digitalarkivet-side og finn `og:image`-URL."""
    raw = _http_get_bytes(view_url, timeout=timeout)
    html_text = raw.decode("utf-8", errors="ignore")
    return parse_digitalarkivet_html(html_text, view_url=view_url)


def expand_page_numbers(startside: int, sluttside: int) -> list[int]:
    """Returner sidetal i halvope intervall [startside, sluttside) (eller [startside] om like)."""
    if sluttside > startside:
        return list(range(startside, sluttside))
    return [startside]


def iter_matching_rows(
    scanrefs_path: Path,
    *,
    levels: set[str] | None = None,
    listetypes: set[str] | None = None,
    knrs: set[str] | None = None,
) -> list[dict[str, str]]:
    """Les og filtrer rader frå scanrefs.csv."""
    matched: list[dict[str, str]] = []
    with scanrefs_path.open("r", encoding="utf-8", errors="replace") as fh:
        header = fh.readline()
        fh.seek(0)
        delim = "\t" if "\t" in header else (";" if ";" in header else ",")
        reader = csv.DictReader(fh, delimiter=delim)
        for row in reader:
            raw_knr = (row.get("knr") or "").strip()
            if not raw_knr:
                continue
            try:
                knr = normalize_knr(raw_knr)
            except ValueError:
                continue
            if knrs and knr not in knrs:
                continue

            lt = (row.get("Listetype") or row.get("listetype") or "").strip()
            if listetypes and lt.lower() not in listetypes:
                continue

            norm_lvl = normalize_level(lt, knr=knr, allow_diverse=True)
            if levels and norm_lvl not in levels:
                continue

            row["_knr"] = knr
            row["_listetype"] = lt
            row["_level"] = norm_lvl
            matched.append(row)
    return matched


def download_from_scanrefs(
    scanrefs_path: Path,
    out_dir: Path,
    *,
    levels: set[str] | None = None,
    listetypes: set[str] | None = None,
    knrs: set[str] | None = None,
    max_pages: int | None = None,
    delay_seconds: float = 0.35,
    overwrite: bool = False,
    dry_run: bool = False,
    timeout: float = 30.0,
) -> dict[str, int]:
    """Last ned bilete frå Digitalarkivet basert på rader i scanrefs.csv."""
    rows = iter_matching_rows(
        scanrefs_path,
        levels=levels,
        listetypes=listetypes,
        knrs=knrs,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "download_log.tsv"
    write_header = not log_path.exists()

    stats = {
        "matched_rows": len(rows),
        "downloaded": 0,
        "skipped_existing": 0,
        "klausulert": 0,
        "missing_og_image": 0,
        "errors": 0,
    }
    processed_pages = 0

    with log_path.open("a", encoding="utf-8", newline="") as log_fh:
        writer = csv.writer(log_fh, delimiter="\t")
        if write_header:
            writer.writerow(
                ["knr", "kildeid", "level", "listetype", "page", "view_url", "image_url", "local_file", "status"]
            )

        for row in rows:
            knr = row["_knr"]
            kildeid = (row.get("kildeid") or "").strip()
            lt = row["_listetype"]
            level = row["_level"]
            startlink = (row.get("startlink") or "").strip()
            if not startlink or "/" not in startlink:
                continue

            try:
                startside = int(row.get("Startside") or row.get("startside") or "1")
                sluttside = int(row.get("sluttside") or str(startside + 1))
            except ValueError:
                continue

            base_view = startlink.rsplit("/", 1)[0]
            for page_num in expand_page_numbers(startside, sluttside):
                if max_pages is not None and processed_pages >= max_pages:
                    return stats
                processed_pages += 1
                view_url = f"{base_view}/{page_num}"

                if dry_run:
                    print(f"[DRY] {knr} {level} ({lt}) s.{page_num}: {view_url}")
                    continue

                try:
                    meta = fetch_page_meta(view_url, timeout=timeout)
                    if meta.klausulert:
                        stats["klausulert"] += 1
                        print(f"[KLAUSUL] {knr} s.{page_num}: {view_url}")
                        writer.writerow([knr, kildeid, level, lt, page_num, view_url, "", "", "klausulert"])
                        continue
                    if not meta.og_image_url:
                        stats["missing_og_image"] += 1
                        print(f"[INGEN OG:IMAGE] {knr} s.{page_num}: {view_url}")
                        writer.writerow([knr, kildeid, level, lt, page_num, view_url, "", "", "missing_og_image"])
                        continue

                    fname = filename_from_image_url(meta.og_image_url)
                    target_dir = out_dir / knr / level
                    target_dir.mkdir(parents=True, exist_ok=True)
                    target_file = target_dir / fname

                    if target_file.is_file() and not overwrite:
                        stats["skipped_existing"] += 1
                        print(f"[HOPP] {target_file} finst allereie")
                        writer.writerow(
                            [knr, kildeid, level, lt, page_num, view_url, meta.og_image_url, str(target_file), "skipped"]
                        )
                    else:
                        img_bytes = _http_get_bytes(meta.og_image_url, timeout=timeout)
                        target_file.write_bytes(img_bytes)
                        stats["downloaded"] += 1
                        print(f"[OK  ] {knr} s.{page_num} -> {target_file} ({len(img_bytes)} bytes)")
                        writer.writerow(
                            [knr, kildeid, level, lt, page_num, view_url, meta.og_image_url, str(target_file), "ok"]
                        )
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    stats["errors"] += 1
                    print(f"[FEIL] {knr} s.{page_num} ({view_url}): {exc}", file=sys.stderr)
                    writer.writerow([knr, kildeid, level, lt, page_num, view_url, "", "", f"error:{exc}"])

                if delay_seconds > 0:
                    time.sleep(delay_seconds)

    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="census1920-download",
        description="Last ned bilete frå Digitalarkivet via `og:image`-metatag basert på scanrefs.csv.",
    )
    parser.add_argument(
        "--scanrefs",
        type=Path,
        default=Path("/scan2/cens/dameta/1920/scanrefs.csv"),
        help="Sti til scanrefs.csv.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Målmappe for nedlasta bilete (organisert som <out-dir>/<knr>/<nivå>/<fil>.jpg).",
    )
    parser.add_argument(
        "--level",
        nargs="*",
        default=None,
        help="Filtrer på normalisert nivåkode (t.d. 08korrespondanse, 07skipsliste).",
    )
    parser.add_argument(
        "--listetype",
        nargs="*",
        default=None,
        help="Filtrer på eksakt Listetype (t.d. Korrespondanse Korespondanse).",
    )
    parser.add_argument(
        "--knr",
        nargs="*",
        default=None,
        help="Valfri liste med 4-sifra kommunenummer.",
    )
    parser.add_argument("--max-pages", type=int, default=None, help="Maks antal sider å hente i denne køyringa.")
    parser.add_argument("--delay", type=float, default=0.35, help="Pause i sekund mellom kvart oppslag.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    levels = {normalize_level(lv, allow_diverse=True) for lv in args.level} if args.level else None
    listetypes = {lt.strip().lower() for lt in args.listetype} if args.listetype else None
    knrs = {normalize_knr(k) for k in args.knr} if args.knr else None

    stats = download_from_scanrefs(
        args.scanrefs,
        args.out_dir,
        levels=levels,
        listetypes=listetypes,
        knrs=knrs,
        max_pages=args.max_pages,
        delay_seconds=args.delay,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )
    print(f"\nOppsummering: {stats}")
    return 0 if stats["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

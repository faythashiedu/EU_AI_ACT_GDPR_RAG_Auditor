#!/usr/bin/env python3
"""Phase 1 - build the legal corpus for the EU AI Act & GDPR auditor.

Fetches the two regulations as official XHTML from the EU Publications Office
(CELLAR) and writes one JSONL record per chunk to ``data/chunks.jsonl``.

Chunking is structure-aware and uses the ELI markup ids that the Publications
Office emits, so no sentence splitting or heuristics decide chunk boundaries:

    div#art_N        an Article; its numbered paragraphs are div#NNN.PPP
    div#rct_N        a Recital
    div#anx_III      an Annex (AI Act only)
    div#cpt_III      a Chapter (metadata only, never chunked alone)

Rules (from the project spec):
  * a short Article is one chunk;
  * a long Article is split at its numbered paragraphs, and a paragraph that is
    still longer than ``retrieval.chunk_max_chars`` is split on sentence ends;
  * Recitals and Annexes are separate chunks with their own doc_type.

Usage
-----
    python ingest.py                        # reuse data/raw/, download if absent
    python ingest.py --refresh              # force a fresh download
    python ingest.py --file AI_ACT=C:\\path\\ai_act.xhtml --file GDPR=C:\\path\\gdpr.xhtml

``--file`` is the manual-download fallback: point it at any local copy of the
official text (the XHTML/HTML from EUR-Lex) and nothing is fetched.
Nothing is written to the network cache except data/raw/, which is gitignored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import warnings
from collections import Counter, OrderedDict
from typing import Any, Iterable

import requests
import yaml
from bs4 import BeautifulSoup

try:  # bs4 4.x only; keeps the fallback parser quiet
    from bs4 import XMLParsedAsHTMLWarning

    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
except Exception:  # pragma: no cover - very old bs4
    pass


# --- ELI id patterns -------------------------------------------------------
RE_ARTICLE = re.compile(r"^art_(\d+)$")
RE_PARAGRAPH = re.compile(r"^(\d{3})\.(\d{3})$")
RE_RECITAL = re.compile(r"^rct_(\d+)$")
RE_ANNEX = re.compile(r"^anx_([IVXL]+)$")
RE_CHAPTER = re.compile(r"^cpt_([IVXL]+)$")
RE_LEADING_MARKER = re.compile(r"^\((\d{1,3})\)\s+")

FETCH_HEADERS = {
    "Accept": "application/xhtml+xml",
    "Accept-Language": "en",
    "User-Agent": "eu-ai-act-gdpr-auditor/0.1 (+https://github.com/; research prototype)",
}

DOC_LABELS = {"AI_ACT": "AI Act", "GDPR": "GDPR"}
DOC_TYPE_ORDER = {"article": 0, "recital": 1, "annex": 2}


# --- small helpers ---------------------------------------------------------
def normalize(text: str) -> str:
    """Collapse the OJ's layout whitespace and non-breaking spaces."""
    text = (
        text.replace("\xa0", " ")
        .replace("\u00ad", "")  # soft hyphen
        .replace("\u200b", "")  # zero-width space
        .replace("\ufeff", "")
    )
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def block_text(el: Any) -> str:
    """Readable text for one markup block (tables flatten to '1. text')."""
    if el is None:
        return ""
    return normalize(el.get_text(" ", strip=True))


def clean_title(text: str) -> str:
    """Title text without the stray markup characters the OJ XHTML emits.

    AI Act Art. 1 ships as ``Subject matter` `` in the official XHTML (one
    trailing backtick, an upstream typo). The title is display metadata, not
    quoted legal text, so the stray character is dropped; the chunk body is
    left byte-for-byte as published.
    """
    return text.strip().strip("`").strip()


def split_long(text: str, max_chars: int) -> list[str]:
    """Split on sentence ends, then hard-split any sentence that is still huge."""
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    buffer = ""
    for sentence in re.split(r"(?<=[.;:])\s+", text):
        while len(sentence) > max_chars:
            cut = sentence.rfind(" ", 0, max_chars)
            if cut < max_chars // 2:  # no usable space; cut mid-word
                cut = max_chars
            if buffer:
                pieces.append(buffer)
                buffer = ""
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if not sentence:
            continue
        if buffer and len(buffer) + 1 + len(sentence) > max_chars:
            pieces.append(buffer)
            buffer = sentence
        else:
            buffer = f"{buffer} {sentence}".strip() if buffer else sentence
    if buffer:
        pieces.append(buffer)
    return [p for p in pieces if p]


def make_label(doc_label: str, doc_type: str, number: Any, paragraph: str | None) -> str:
    if doc_type == "article":
        return f"{doc_label}, Art. {number}" + (f"({paragraph})" if paragraph else "")
    if doc_type == "recital":
        return f"{doc_label}, Recital {number}"
    return f"{doc_label}, Annex {number}"


def chapter_titles(soup: BeautifulSoup) -> dict[str, str]:
    """Map chapter id -> 'III - High-risk AI systems' (from the OJ markup)."""
    titles: dict[str, str] = {}
    for cpt in soup.find_all("div", id=RE_CHAPTER):
        numeral = RE_CHAPTER.match(cpt["id"]).group(1)
        title_el = cpt.find("div", class_="eli-title", recursive=False)
        title = block_text(title_el)
        if not title:
            heading = cpt.find("p", class_="oj-ti-section-2")
            title = block_text(heading)
        titles[cpt["id"]] = f"{numeral} - {title}" if title else numeral
    return titles


def chapter_for(el: Any, titles: dict[str, str], default: str) -> str:
    cpt = el.find_parent("div", id=RE_CHAPTER)
    if cpt is None:
        return default
    return titles.get(cpt["id"], default)


def chunk_id(regulation: str, doc_type: str, number: Any, paragraph: str | None, part: int) -> str:
    key = f"{regulation}:{doc_type}:{number}"
    if paragraph is not None:
        key += f":{paragraph}"
    if part:
        key += f":s{part}"
    return key


# --- fetching --------------------------------------------------------------
def fetch_document(
    doc_cfg: dict[str, Any], refresh: bool, overrides: dict[str, str]
) -> str:
    regulation = doc_cfg["regulation"]
    if regulation in overrides:
        path = overrides[regulation]
        if not os.path.isfile(path):
            raise SystemExit(f"--file {regulation}={path}: no such file")
        print(f"[ingest] {regulation}: using local file {path}")
        return path

    dest = doc_cfg["local_file"]
    if os.path.exists(dest) and not refresh and os.path.getsize(dest) > 100_000:
        print(f"[ingest] {regulation}: reusing {dest} ({os.path.getsize(dest):,} bytes)")
        return dest

    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            response = requests.get(doc_cfg["fetch_url"], headers=FETCH_HEADERS, timeout=180)
            response.raise_for_status()
            body = response.content
            if len(body) < 100_000:
                raise RuntimeError(f"suspiciously small body ({len(body)} bytes)")
            if b"eli-subdivision" not in body:
                raise RuntimeError("response is not the expected ELI XHTML document")
            tmp = dest + ".part"
            with open(tmp, "wb") as handle:
                handle.write(body)
            os.replace(tmp, dest)
            print(
                f"[ingest] {regulation}: downloaded {len(body):,} bytes "
                f"from {doc_cfg['fetch_url']}"
            )
            return dest
        except Exception as exc:  # network is flaky on this machine
            last_error = exc
            print(f"[ingest] {regulation}: attempt {attempt} failed: {exc}", file=sys.stderr)
            if attempt < 3:
                time.sleep(2 * attempt)
    raise SystemExit(
        f"Could not download {regulation}. Re-run later, or download the text by hand and "
        f"pass --file {regulation}=<path>. See data/SOURCES.md for the manual steps. "
        f"Last error: {last_error}"
    )


def load_soup(path: str) -> tuple[BeautifulSoup, str]:
    """Parse as XML (faithful) and fall back to HTML with a warning."""
    with open(path, "rb") as handle:
        raw = handle.read()
    try:
        return BeautifulSoup(raw, "lxml-xml"), "xml"
    except Exception as exc:
        print(f"[ingest] XML parse failed ({exc}); falling back to HTML parser", file=sys.stderr)
        return BeautifulSoup(raw, "lxml"), "html"


# --- chunk builders --------------------------------------------------------
def build_chunk(
    doc_cfg: dict[str, Any],
    retrieved_at: str,
    doc_type: str,
    number: Any,
    paragraph: str | None,
    title: str,
    chapter: str,
    text: str,
    part: int = 0,
) -> dict[str, Any]:
    regulation = doc_cfg["regulation"]
    label = DOC_LABELS.get(regulation, regulation)
    return {
        "id": chunk_id(regulation, doc_type, number, paragraph, part),
        "regulation": regulation,
        "regulation_label": label,
        "celex": doc_cfg["celex"],
        "doc_type": doc_type,
        "number": number,
        "paragraph": paragraph,
        "title": title,
        "chapter": chapter,
        "citation_label": make_label(label, doc_type, number, paragraph),
        "text": text,
        "char_len": len(text),
        "source_url": doc_cfg["source_url"],
        "retrieved_at": retrieved_at,
    }


def article_units(article: Any, number: int) -> list[tuple[str | None, str]]:
    """(paragraph_number, text) for the article's own paragraphs, in order."""
    units: list[tuple[str | None, str]] = []
    for child in article.find_all(recursive=False):
        child_classes = child.get("class") or []
        if "oj-ti-art" in child_classes or "eli-title" in child_classes:
            continue
        match = RE_PARAGRAPH.match(child.get("id") or "")
        text = block_text(child)
        if not text:
            continue
        if match and int(match.group(1)) == number:
            units.append((str(int(match.group(2))), text))
        elif match:
            # paragraph of a different article: nested/odd markup, skip
            continue
        else:
            # Numbered definitions / points live in tables as "(1) ..." or
            # "(a) ...". A numeric marker is the paragraph number for citation;
            # lettered points keep paragraph=None and are cited at article level.
            marker = RE_LEADING_MARKER.match(text)
            units.append((marker.group(1) if marker else None, text))
    return units


def parse_articles(
    soup: BeautifulSoup,
    doc_cfg: dict[str, Any],
    retrieved_at: str,
    max_chars: int,
    chapters: dict[str, str],
    problems: list[str],
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    articles = soup.find_all("div", id=RE_ARTICLE)
    for article in articles:
        number = int(RE_ARTICLE.match(article["id"]).group(1))
        heading = article.find("p", class_="oj-ti-art")
        title = clean_title(block_text(article.find("div", class_="eli-title", recursive=False)))
        if not title:
            title = clean_title(block_text(heading).replace(f"Article {number}", ""))
        chapter = chapter_for(article, chapters, "Preamble")
        units = article_units(article, number)
        if not units:
            problems.append(f"{doc_cfg['regulation']} art. {number}: no body text found")
            continue

        total = sum(len(text) for _, text in units)
        if total <= max_chars:
            chunks.append(
                build_chunk(
                    doc_cfg, retrieved_at, "article", number, None, title, chapter,
                    "\n".join(text for _, text in units),
                )
            )
            continue

        # Long article: one chunk per numbered paragraph (the spec rule). Blocks
        # with no paragraph number are lettered points / lead-ins; they are
        # grouped in document order up to chunk_max_chars, because a single
        # "(d) keep the documentation referred to in Article 18" retrieves
        # badly on its own. A short lead-in ending in ':' is glued to whatever
        # follows it so "Providers of high-risk AI systems shall:" is never a
        # chunk by itself.
        groups: list[tuple[str | None, str]] = []
        buffer: list[str] = []
        buffer_len = 0
        lead_in: str | None = None

        def flush_buffer() -> None:
            nonlocal buffer, buffer_len
            if buffer:
                groups.append((None, "\n".join(buffer)))
                buffer, buffer_len = [], 0

        for paragraph, text in units:
            if paragraph is None:
                if lead_in is None and len(text) <= 250 and text.rstrip().endswith(":"):
                    lead_in = text
                    continue
                if lead_in is not None:
                    buffer.insert(0, lead_in)
                    buffer_len += len(lead_in) + 1
                    lead_in = None
                if buffer and buffer_len + 1 + len(text) > max_chars:
                    flush_buffer()
                buffer.append(text)
                buffer_len += len(text) + 1
                continue

            # numbered paragraph: it gets its own chunk
            if lead_in is not None:
                text = f"{lead_in}\n{text}"
                lead_in = None
            if buffer:
                if buffer_len + 2 + len(text) <= max_chars:
                    # join separately: a backslash inside an f-string expression
                    # is a SyntaxError on Python 3.11, which Spaces targets
                    joined = "\n".join(buffer)
                    text = f"{joined}\n{text}"
                else:
                    flush_buffer()
                buffer, buffer_len = [], 0
            groups.append((paragraph, text))

        if lead_in is not None:
            buffer.insert(0, lead_in)
        flush_buffer()

        unnumbered = 0
        for paragraph, text in groups:
            pieces = split_long(text, max_chars) if len(text) > max_chars else [text]
            for index, piece in enumerate(pieces):
                if paragraph is None:
                    chunks.append(
                        build_chunk(
                            doc_cfg, retrieved_at, "article", number, None, title,
                            chapter, piece, part=unnumbered,
                        )
                    )
                    unnumbered += 1
                else:
                    chunks.append(
                        build_chunk(
                            doc_cfg, retrieved_at, "article", number, paragraph, title,
                            chapter, piece, part=index,
                        )
                    )

    numbers = [int(RE_ARTICLE.match(article["id"]).group(1)) for article in articles]
    missing = [n for n in range(1, max(numbers) + 1) if n not in set(numbers)] if numbers else []
    print(f"[ingest] {doc_cfg['regulation']}: {len(numbers)} articles parsed")
    if missing:
        problems.append(f"{doc_cfg['regulation']}: missing article numbers {missing}")
    return chunks


def parse_recitals(
    soup: BeautifulSoup, doc_cfg: dict[str, Any], retrieved_at: str, max_chars: int
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for recital in soup.find_all("div", id=RE_RECITAL):
        number = int(RE_RECITAL.match(recital["id"]).group(1))
        text = block_text(recital)
        if not text:
            continue
        for index, piece in enumerate(split_long(text, max_chars)):
            chunks.append(
                build_chunk(
                    doc_cfg, retrieved_at, "recital", number, None,
                    f"Recital {number}", "Recitals", piece, part=index,
                )
            )
    return chunks


def parse_annexes(
    soup: BeautifulSoup, doc_cfg: dict[str, Any], retrieved_at: str, max_chars: int
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for annex in soup.find_all("div", id=RE_ANNEX):
        numeral = RE_ANNEX.match(annex["id"]).group(1)
        headings = annex.find_all("p", class_="oj-doc-ti")
        annex_title = ""
        for heading in headings:
            text = block_text(heading)
            if text.upper().startswith("ANNEX"):
                continue
            annex_title = text
            break
        if not annex_title:
            annex_title = f"Annex {numeral}"

        units: list[str] = []
        for child in annex.find_all(recursive=False):
            if "oj-doc-ti" in (child.get("class") or []):
                continue
            text = block_text(child)
            if text:
                units.append(text)
        if not units:
            continue

        header = f"ANNEX {numeral} - {annex_title}"
        # The header is prepended to every annex chunk, so it must come out of
        # the character budget or the chunk silently exceeds chunk_max_chars.
        budget = max(400, max_chars - len(header) - 1)
        buffer = ""
        part = 0
        for unit in units:
            for piece in split_long(unit, budget):
                if buffer and len(buffer) + 1 + len(piece) > budget:
                    chunks.append(
                        build_chunk(
                            doc_cfg, retrieved_at, "annex", numeral, None,
                            annex_title, "Annexes", f"{header}\n{buffer}", part=part,
                        )
                    )
                    part += 1
                    buffer = piece
                else:
                    buffer = f"{buffer}\n{piece}".strip() if buffer else piece
        if buffer:
            chunks.append(
                build_chunk(
                    doc_cfg, retrieved_at, "annex", numeral, None,
                    annex_title, "Annexes", f"{header}\n{buffer}", part=part,
                )
            )
    return chunks


# --- main ------------------------------------------------------------------
def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build data/chunks.jsonl from the official texts.")
    parser.add_argument("--config", default="config.yaml", help="path to config.yaml")
    parser.add_argument("--refresh", action="store_true", help="re-download even if data/raw/ exists")
    parser.add_argument(
        "--file",
        action="append",
        default=[],
        metavar="REGULATION=PATH",
        help="use a local copy instead of downloading (repeatable), e.g. --file GDPR=./gdpr.xhtml",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def parse_overrides(values: list[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"--file expects REGULATION=PATH, got: {value}")
        key, path = value.split("=", 1)
        overrides[key.strip().upper()] = path.strip().strip('"')
    return overrides


def load_config(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main(argv: Iterable[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args(argv)
    cfg = load_config(args.config)
    max_chars = int(cfg["retrieval"]["chunk_max_chars"])
    retrieved_at = str(cfg["corpus"]["retrieved_at"])
    out_path = cfg["paths"]["chunks"]
    overrides = parse_overrides(args.file)

    all_chunks: list[dict[str, Any]] = []
    problems: list[str] = []
    file_report: list[tuple[str, str, int, str, str]] = []

    for doc_cfg in cfg["corpus"]["documents"]:
        path = fetch_document(doc_cfg, args.refresh, overrides)
        with open(path, "rb") as handle:
            payload = handle.read()
        soup, parser_used = load_soup(path)
        chapters = chapter_titles(soup)
        doc_chunks = (
            parse_articles(soup, doc_cfg, retrieved_at, max_chars, chapters, problems)
            + parse_recitals(soup, doc_cfg, retrieved_at, max_chars)
            + parse_annexes(soup, doc_cfg, retrieved_at, max_chars)
        )
        replacements = payload.decode("utf-8", errors="replace").count("\ufffd")
        file_report.append(
            (doc_cfg["regulation"], parser_used, len(payload), hashlib.sha256(payload).hexdigest(), str(replacements))
        )
        all_chunks.extend(doc_chunks)

    if not all_chunks:
        print("No chunks produced - aborting.", file=sys.stderr)
        return 1

    ids = Counter(chunk["id"] for chunk in all_chunks)
    duplicates = [key for key, count in ids.items() if count > 1]
    if duplicates:
        problems.append(f"duplicate chunk ids: {duplicates[:5]}")

    for chunk in all_chunks:
        if chunk["char_len"] > max_chars:
            problems.append(f"{chunk['id']}: {chunk['char_len']} chars exceeds {max_chars}")

    all_chunks.sort(
        key=lambda c: (c["regulation"], DOC_TYPE_ORDER.get(c["doc_type"], 9), _sort_number(c["number"]))
    )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        for chunk in all_chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    # ---- report ----
    print()
    for regulation, parser_used, size, digest, replacements in file_report:
        print(
            f"{regulation:<7} parser={parser_used:<4} bytes={size:>9,} "
            f"U+FFFD={replacements} sha256={digest[:16]}..."
        )

    print()
    print(
        f"{'regulation':<10}{'art_chunks':>11}{'recital_chunks':>15}"
        f"{'annex_chunks':>14}{'total':>7}{'avg chars':>11}{'max chars':>10}"
    )
    for regulation in {chunk["regulation"] for chunk in all_chunks}:
        subset = [chunk for chunk in all_chunks if chunk["regulation"] == regulation]
        counts = Counter(chunk["doc_type"] for chunk in subset)
        chars = [chunk["char_len"] for chunk in subset]
        print(
            f"{regulation:<10}{counts.get('article', 0):>11}{counts.get('recital', 0):>15}"
            f"{counts.get('annex', 0):>14}{len(subset):>7}{sum(chars) // len(chars):>11}{max(chars):>10}"
        )

    print()
    print(f"chunks written to {out_path}: {len(all_chunks)}")
    print(f"article chunks without a title: {sum(1 for c in all_chunks if c['doc_type'] == 'article' and not c['title'])}")
    if problems:
        print(f"\nPROBLEMS ({len(problems)}):")
        for problem in problems[:10]:
            print(f"  - {problem}")
    else:
        print("no structural problems detected")

    print("\n--- 5 sample chunks ---")
    wanted = [
        ("AI_ACT", "article", 6, "1"),
        ("AI_ACT", "article", 5, "1"),
        ("AI_ACT", "recital", 1, None),
        ("AI_ACT", "annex", "III", None),
        ("GDPR", "article", 35, "1"),
    ]
    by_id = {chunk["id"]: chunk for chunk in all_chunks}
    for regulation, doc_type, number, paragraph in wanted:
        key = f"{regulation}:{doc_type}:{number}"
        if paragraph is not None:
            key += f":{paragraph}"
        chunk = by_id.get(key) or next(
            (c for c in all_chunks if c["regulation"] == regulation and c["doc_type"] == doc_type),
            None,
        )
        if chunk is None:
            print(f"\n[missing sample {key}]")
            continue
        print(f"\n[{chunk['id']}] {chunk['citation_label']} | {chunk['title']} | chapter={chunk['chapter']}")
        print(f"  chars={chunk['char_len']} source={chunk['source_url']} retrieved_at={chunk['retrieved_at']}")
        preview = chunk["text"][:700].replace("\n", " / ")
        print(f"  {preview}{' ...' if chunk['char_len'] > 700 else ''}")
    return 0


def _sort_number(number: Any) -> tuple[int, Any]:
    if isinstance(number, int):
        return (0, number)
    return (1, str(number))


if __name__ == "__main__":
    raise SystemExit(main())

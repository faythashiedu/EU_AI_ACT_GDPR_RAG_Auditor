#!/usr/bin/env python3
"""Phase 3 - post-generation citation verifier.

A language model will occasionally cite a provision that was never retrieved:
a plausible-looking ``[AI Act, Art. 99]``, a recital number it "remembers",
or a bare ``[Art. 6]`` that exists in both regulations. This module checks
every bracket citation in an answer against the chunks that were actually
retrieved for that question, then rewrites the answer:

  * backed      -> the citation is rewritten to the canonical chunk label
                   ("Art. 6(2)" becomes "AI Act, Art. 6(2)")
  * ambiguous   -> it matches provisions in both regulations; left as written
                   but reported, because guessing would hide one of them
  * unbacked    -> the citation is stripped from the text and reported, so the
                   answer cannot borrow authority from a passage not supplied

The verifier checks provenance only: that the cited provision was retrieved.
It cannot tell whether the sentence is a fair reading of it. A visible warning
is the honest output of that limit.

Usage
-----
    python citations.py --self-test          # offline, no model, no API key
    python citations.py "answer text" --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable

REFUSAL = "Not found in the indexed texts"

DISCLAIMER = (
    "Automated first-pass triage based on the indexed text of Regulation (EU) 2024/1689 "
    "and Regulation (EU) 2016/679. Not legal advice. Verify with a qualified professional "
    "and the official Journal."
)

# A citation is a bracketed group that is not a Markdown link and is short
# enough to be a citation rather than prose in brackets.
BRACKET_RE = re.compile(r"\[([^\[\]\n]{2,120})\](?!\()")

AI_ACT_RE = re.compile(
    r"\b(ai\s+act|artificial\s+intelligence\s+act|2024/1689|32024r1689)\b", re.IGNORECASE
)
GDPR_RE = re.compile(
    r"\b(gdpr|general\s+data\s+protection\s+regulation|2016/679|32016r0679)\b", re.IGNORECASE
)
KIND_RE = re.compile(r"\b(art(?:icle)?|annex|recital)\b\.?", re.IGNORECASE)
SEGMENT_SPLIT = re.compile(r",|\band\b", re.IGNORECASE)
SEGMENT_NUM_RE = re.compile(r"\s*(\d{1,3}|[IVXLCDM]{1,7})\s*(?:\(\s*(\d{1,3})\s*\))?")
PARA_WORD_RE = re.compile(r"\b(?:paragraph|para\.?|¶)\s*(\d{1,3})", re.IGNORECASE)

REGULATION_LABEL = {"AI_ACT": "AI Act", "GDPR": "GDPR"}
DOC_LABEL = {"article": "Art.", "annex": "Annex", "recital": "Recital"}

_ROMAN = (
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
    (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
)


def int_to_roman(value: int) -> str:
    if not 0 < value < 4000:
        raise ValueError(f"{value} has no roman numeral")
    out: list[str] = []
    for amount, numeral in _ROMAN:
        while value >= amount:
            out.append(numeral)
            value -= amount
    return "".join(out)


def roman_to_int(text: str) -> int | None:
    """Strict roman parsing: 'IIII' is rejected, 'IV' is 4."""
    text = text.strip().upper()
    if not text or any(char not in "IVXLCDM" for char in text):
        return None
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    previous = 0
    for char in reversed(text):
        value = values[char]
        total += -value if value < previous else value
        previous = max(previous, value)
    return total if int_to_roman(total) == text else None


def detect_regulation(text: str) -> str | None:
    if AI_ACT_RE.search(text):
        return "AI_ACT"
    if GDPR_RE.search(text):
        return "GDPR"
    return None


@dataclass(frozen=True)
class Citation:
    regulation: str | None
    doc_type: str
    number: int
    paragraph: str | None = None
    raw: str = ""

    def describe(self) -> str:
        label = DOC_LABEL[self.doc_type]
        number = int_to_roman(self.number) if self.doc_type == "annex" else str(self.number)
        text = f"{label} {number}"
        if self.paragraph:
            text += f"({self.paragraph})"
        if self.regulation:
            text = f"{REGULATION_LABEL[self.regulation]}, {text}"
        return text


def parse_inner(inner: str) -> list[Citation]:
    """Parse one bracketed group into citations. Empty list = not a citation."""
    found: list[Citation] = []
    for part in inner.split(";"):
        kind_match = KIND_RE.search(part)
        if not kind_match:
            continue
        word = kind_match.group(1).lower()
        doc_type = "article" if word.startswith("art") else word
        regulation = detect_regulation(part)
        rest = part[kind_match.end():]
        for segment in SEGMENT_SPLIT.split(rest):
            number_match = SEGMENT_NUM_RE.match(segment)
            if not number_match:
                continue
            token = number_match.group(1)
            paragraph = number_match.group(2)
            if paragraph is None:
                para_match = PARA_WORD_RE.search(segment)
                paragraph = para_match.group(1) if para_match else None
            if doc_type == "annex":
                number = roman_to_int(token)
                if number is None and token.isdigit():
                    number = int(token)
                if number is None:
                    continue
            else:
                if not token.isdigit():
                    continue
                number = int(token)
                if paragraph is not None:
                    paragraph = str(int(paragraph))
            found.append(Citation(regulation, doc_type, number, paragraph, part.strip()))
    return found


def _chunk_number(chunk: dict[str, Any]) -> int | None:
    raw = chunk.get("number")
    if isinstance(raw, int):
        return raw
    text = str(raw).strip()
    if text.isdigit():
        return int(text)
    return roman_to_int(text)


def _paragraph_covers(stored: str, cited: str) -> bool:
    """A chunk holding '2-3' covers paragraph 3; a chunk holding '2' does not."""
    if stored == cited:
        return True
    low, _, high = stored.partition("-")
    if low.isdigit() and high.isdigit() and cited.isdigit():
        return int(low) <= int(cited) <= int(high)
    return False


def chunk_backs(chunk: dict[str, Any], citation: Citation) -> bool:
    """True when this retrieved chunk is the provision the answer cited."""
    if citation.regulation and chunk.get("regulation") != citation.regulation:
        return False
    if chunk.get("doc_type") != citation.doc_type:
        return False
    if _chunk_number(chunk) != citation.number:
        return False
    if citation.doc_type != "article":
        return True
    stored = str(chunk.get("paragraph") or "")
    if not citation.paragraph:
        return True  # citing the whole article: any of its chunks backs it
    if not stored:
        return True  # unsplit article: the whole text contains every paragraph
    return _paragraph_covers(stored, citation.paragraph)


def verify_labels(
    labels: Iterable[str], retrieved: list[dict[str, Any]]
) -> tuple[list[str], list[str]]:
    """Split citation labels into (backed canonical labels, unbacked labels).

    Used by audit.py, where citations arrive as structured strings rather than
    as brackets inside prose. A label that cannot be parsed at all counts as
    unbacked: the model must use a label copied from CONTEXT.
    """
    backed: list[str] = []
    unbacked: list[str] = []
    for label in labels:
        citations = parse_inner(str(label))
        if not citations:
            if str(label) not in unbacked:
                unbacked.append(str(label))
            continue
        canonical: list[str] = []
        for citation in citations:
            for chunk in retrieved:
                if chunk_backs(chunk, citation):
                    name = str(chunk.get("citation_label") or "")
                    if name and name not in canonical:
                        canonical.append(name)
        if canonical:
            for name in canonical:
                if name not in backed:
                    backed.append(name)
        elif str(label) not in unbacked:
            unbacked.append(str(label))
    return backed, unbacked


@dataclass
class CitationCheck:
    citation: Citation
    status: str  # "backed" | "ambiguous" | "unbacked"
    chunk_ids: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "citation": self.citation.describe(),
            "status": self.status,
            "chunk_ids": self.chunk_ids,
            "labels": self.labels,
        }


@dataclass
class Verification:
    text: str
    checks: list[CitationCheck] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def backed(self) -> list[CitationCheck]:
        return [check for check in self.checks if check.status == "backed"]

    @property
    def unbacked(self) -> list[CitationCheck]:
        return [check for check in self.checks if check.status == "unbacked"]

    @property
    def ambiguous(self) -> list[CitationCheck]:
        return [check for check in self.checks if check.status == "ambiguous"]

    @property
    def labels(self) -> list[str]:
        seen: list[str] = []
        for check in self.backed:
            for label in check.labels:
                if label not in seen:
                    seen.append(label)
        return seen

    @property
    def ok(self) -> bool:
        return bool(self.backed) and not self.unbacked

    def warning_text(self) -> str:
        return " ".join(self.warnings)

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "ok": self.ok,
            "backed": [check.as_dict() for check in self.backed],
            "unbacked": [check.as_dict() for check in self.unbacked],
            "ambiguous": [check.as_dict() for check in self.ambiguous],
            "warnings": self.warnings,
        }


def _tidy(text: str) -> str:
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"[ \t]+(\n|$)", r"\1", text)
    return text.strip()


def is_refusal(text: str) -> bool:
    return REFUSAL.lower() in re.sub(r"\s+", " ", text.lower())


def verify(answer: str, retrieved: list[dict[str, Any]]) -> Verification:
    """Check every citation in ``answer`` against the chunks given to the model."""
    checks: list[CitationCheck] = []
    edits: list[tuple[int, int, str]] = []

    for match in BRACKET_RE.finditer(answer):
        citations = parse_inner(match.group(1))
        if not citations:
            continue  # bracketed prose, not a citation: leave untouched

        kept_labels: list[str] = []
        any_ambiguous = False
        for citation in citations:
            backing = [chunk for chunk in retrieved if chunk_backs(chunk, citation)]
            labels: list[str] = []
            for chunk in backing:
                label = str(chunk.get("citation_label") or "")
                if label and label not in labels:
                    labels.append(label)
            if not backing:
                checks.append(CitationCheck(citation, "unbacked"))
            elif len(labels) > 1:
                any_ambiguous = True
                checks.append(
                    CitationCheck(
                        citation,
                        "ambiguous",
                        [str(chunk.get("id")) for chunk in backing],
                        labels,
                    )
                )
            else:
                checks.append(
                    CitationCheck(
                        citation,
                        "backed",
                        [str(chunk.get("id")) for chunk in backing],
                        labels,
                    )
                )
                if labels:
                    kept_labels.append(labels[0])

        if any_ambiguous:
            continue  # ambiguous: keep the author's wording, only warn
        if kept_labels:
            new_inner = "; ".join(dict.fromkeys(kept_labels))
            if new_inner != match.group(1):
                edits.append((match.start(), match.end(), f"[{new_inner}]"))
        else:
            edits.append((match.start(), match.end(), ""))

    text = answer
    for start, end, replacement in reversed(edits):
        text = text[:start] + replacement + text[end:]
    text = _tidy(text)

    warnings: list[str] = []
    unbacked = [check for check in checks if check.status == "unbacked"]
    ambiguous = [check for check in checks if check.status == "ambiguous"]
    backed = [check for check in checks if check.status == "backed"]

    if unbacked:
        listed = ", ".join(dict.fromkeys(check.citation.describe() for check in unbacked))
        warnings.append(
            f"Removed {len(unbacked)} citation(s) not backed by a retrieved passage: {listed}."
        )
    if ambiguous:
        listed = ", ".join(dict.fromkeys(check.citation.describe() for check in ambiguous))
        warnings.append(
            f"{len(ambiguous)} citation(s) match provisions in both regulations, so the "
            f"regulation is not pinned down: {listed}."
        )
    if not is_refusal(text) and text and not backed:
        warnings.append(
            "The answer cites no retrieved provision; treat it as unsupported."
        )
    if not checks and text and not is_refusal(text):
        warnings.append("The answer contains no citations at all.")

    return Verification(text=text, checks=checks, warnings=warnings)


# --- self-test -------------------------------------------------------------

RETRIEVED = [
    {
        "id": "AI_ACT:article:6:1", "regulation": "AI_ACT", "doc_type": "article",
        "number": "6", "paragraph": "1", "citation_label": "AI Act, Art. 6(1)",
    },
    {
        "id": "AI_ACT:article:6:2", "regulation": "AI_ACT", "doc_type": "article",
        "number": "6", "paragraph": "2", "citation_label": "AI Act, Art. 6(2)",
    },
    {
        "id": "AI_ACT:recital:93", "regulation": "AI_ACT", "doc_type": "recital",
        "number": "93", "paragraph": None, "citation_label": "AI Act, Recital 93",
    },
    {
        "id": "AI_ACT:annex:III:s1", "regulation": "AI_ACT", "doc_type": "annex",
        "number": "III", "paragraph": None, "citation_label": "AI Act, Annex III",
    },
    {
        "id": "GDPR:article:35:3", "regulation": "GDPR", "doc_type": "article",
        "number": "35", "paragraph": "3", "citation_label": "GDPR, Art. 35(3)",
    },
]

SELF_TEST_CASES = (
    ("A system is high-risk under the listed areas [AI Act, Art. 6(1)].", "backed", 1, 0),
    ("The provider must comply [AI Act, Art. 6(9)].", "unbacked", 0, 1),
    ("Automated decisions need safeguards [GDPR, Art. 22].", "unbacked", 0, 1),
    ("High-risk systems are listed [Art. 6(2)].", "backed", 1, 0),
    ("Screening is listed [AI Act, Annex III].", "backed", 1, 0),
    ("Classification is set out [AI Act, Article 6 paragraph 2].", "backed", 1, 0),
    ("Two rules apply [AI Act, Art. 6(1); GDPR, Art. 22].", "backed", 1, 1),
    ("See [the official text](https://eur-lex.europa.eu) for the wording.", "backed", 0, 0),
    ("The risk is managed [AI Act, Art. 6(3)].", "unbacked", 0, 1),
)


def self_test() -> int:
    failures = 0
    for answer, expected_citation, expected_backed, expected_unbacked in SELF_TEST_CASES:
        result = verify(answer, RETRIEVED)
        if expected_citation == "backed":
            good = len(result.backed) == expected_backed and len(result.unbacked) == expected_unbacked
        else:
            good = len(result.unbacked) == expected_unbacked and len(result.backed) == expected_backed
        status = "PASS" if good else "FAIL"
        failures += 0 if good else 1
        print(f"[{status}] {answer}")
        print(
            f"        backed={len(result.backed)} unbacked={len(result.unbacked)} "
            f"ambiguous={len(result.ambiguous)} -> {result.text!r}"
        )
        if not good:
            print(f"        warnings={result.warnings}")

    # A Markdown link must survive untouched.
    link = verify("[source](https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng)", RETRIEVED)
    if "https://eur-lex.europa.eu" not in link.text:
        failures += 1
        print("[FAIL] markdown link was altered")

    # A refusal must not be warned about as an uncited answer.
    refusal = verify(REFUSAL, RETRIEVED)
    if refusal.warnings:
        failures += 1
        print(f"[FAIL] refusal produced warnings: {refusal.warnings}")

    print(f"\nself-test: {len(SELF_TEST_CASES) + 2} cases, {failures} failure(s)")
    return 1 if failures else 0


def main(argv: Iterable[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Verify citations against retrieved chunks.")
    parser.add_argument("answer", nargs="*", help="answer text to check")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--retrieved", help="JSON file with the retrieved chunk rows")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        return self_test()

    if not args.answer:
        parser.error("give an answer, or --self-test")

    rows = RETRIEVED
    if args.retrieved:
        with open(args.retrieved, encoding="utf-8") as handle:
            payload = json.load(handle)
        rows = payload["results"] if isinstance(payload, dict) else payload

    result = verify(" ".join(args.answer), rows)
    if args.json:
        print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
    else:
        print(result.text)
        for warning in result.warnings:
            print(f"\n[!] {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

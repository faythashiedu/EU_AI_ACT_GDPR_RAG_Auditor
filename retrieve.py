#!/usr/bin/env python3
"""Phase 2 - hybrid retrieval over the indexed corpus.

Two independent rankers are fused with Reciprocal Rank Fusion (RRF, k=60):

  dense   Chroma + fastembed ``bge-small-en-v1.5`` (semantic paraphrase)
  sparse  BM25 over the same text (exact legal vocabulary, article numbers)

RRF is used instead of adding raw scores because cosine distance and BM25 are
on incomparable scales; RRF only needs ranks, so neither ranker's calibration
can dominate. Explicit references in the question ("Art. 6(2) AI Act",
"Article 35 GDPR", "Annex III") are resolved against the corpus and given a
fixed boost, because dense and sparse retrieval both routinely miss the exact
provision the user already named.

Usage
-----
    python retrieve.py "when is a DPIA required?"
    python retrieve.py --demo            # the 5 checkpoint queries, with scores
    python retrieve.py --top-k 8 "high-risk classification"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable

import chromadb
import yaml
from chromadb.config import Settings
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

DEMO_QUERIES = (
    "What makes an AI system high-risk?",
    "When do we need a data protection impact assessment?",
    "What must providers of general-purpose AI models do?",
    "Article 22 GDPR - automated decision-making",
    "What are the transparency duties for chatbots?",
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "has", "have", "how", "if", "in", "is", "it", "its", "of", "on", "or",
    "shall", "should", "that", "the", "their", "there", "these", "this", "to",
    "under", "was", "we", "what", "when", "where", "which", "who", "why", "with",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")
ARTICLE_REF = re.compile(
    r"\b(?:art(?:icle|\.)?)\s*(\d{1,3})(?:\s*\(\s*(\d{1,3})\s*\))?", re.IGNORECASE
)
ANNEX_REF = re.compile(r"\bannex\s+([ivxl]+|\d{1,2})\b", re.IGNORECASE)
RECITAL_REF = re.compile(r"\brecital\s+(\d{1,3})\b", re.IGNORECASE)
AI_ACT_HINT = re.compile(
    r"(ai\s+act|artificial\s+intelligence\s+act|2024/1689|32024r1689)", re.IGNORECASE
)
GDPR_HINT = re.compile(
    r"(gdpr|general\s+data\s+protection\s+regulation|2016/679|32016r0679)", re.IGNORECASE
)


def tokenize(text: str) -> list[str]:
    return [token for token in TOKEN_RE.findall(text.lower()) if token not in STOPWORDS]


@dataclass
class Reference:
    doc_type: str
    number: str
    paragraph: str | None = None
    regulation: str | None = None

    def describe(self) -> str:
        label = {"article": "Art.", "annex": "Annex", "recital": "Recital"}[self.doc_type]
        text = f"{label} {self.number}"
        if self.paragraph:
            text += f"({self.paragraph})"
        if self.regulation:
            text += f" [{self.regulation}]"
        return text


@dataclass
class Hit:
    chunk: dict[str, Any]
    rrf_score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None
    dense_distance: float | None = None
    boosted: bool = False
    title_overlap: float = 0.0
    score: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        row = dict(self.chunk)
        row.update(
            {
                "rrf_score": round(self.rrf_score, 6),
                "score": round(self.score, 6),
                "dense_rank": self.dense_rank,
                "bm25_rank": self.bm25_rank,
                "dense_distance": None if self.dense_distance is None else round(self.dense_distance, 4),
                "reference_boosted": self.boosted,
                "title_overlap": round(self.title_overlap, 3),
            }
        )
        return row


def load_config(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def detect_references(query: str) -> list[Reference]:
    """Find provisions the user named explicitly, with the regulation they meant.

    A reference with ``regulation=None`` matches both regulations (the caller
    then boosts every match). That is deliberate: guessing a regulation from
    "Article 35" alone would silently hide the other one.
    """
    hints: list[tuple[int, str]] = []
    for match in AI_ACT_HINT.finditer(query):
        hints.append((match.start(), "AI_ACT"))
    for match in GDPR_HINT.finditer(query):
        hints.append((match.start(), "GDPR"))

    def regulation_for(position: int) -> str | None:
        if not hints:
            return None
        mentioned = {reg for _, reg in hints}
        if len(mentioned) == 1:
            return next(iter(mentioned))
        return min(hints, key=lambda hint: abs(hint[0] - position))[1]

    references: list[Reference] = []
    seen: set[tuple[str, str, str | None, str | None]] = set()

    def add(reference: Reference) -> None:
        key = (reference.doc_type, reference.number, reference.paragraph, reference.regulation)
        if key not in seen:
            seen.add(key)
            references.append(reference)

    for match in ARTICLE_REF.finditer(query):
        number = str(int(match.group(1)))
        paragraph = str(int(match.group(2))) if match.group(2) else None
        add(Reference("article", number, paragraph, regulation_for(match.start())))
    for match in ANNEX_REF.finditer(query):
        add(Reference("annex", match.group(1).upper(), None, regulation_for(match.start())))
    for match in RECITAL_REF.finditer(query):
        add(Reference("recital", str(int(match.group(1))), None, regulation_for(match.start())))
    return references


class Retriever:
    def __init__(self, config_path: str = "config.yaml", top_k: int | None = None) -> None:
        self.cfg = load_config(config_path)
        retrieval = self.cfg["retrieval"]
        self.top_k = int(top_k or retrieval["top_k"])
        self.dense_k = int(retrieval["dense_k"])
        self.bm25_k = int(retrieval["bm25_k"])
        self.rrf_k = int(retrieval["rrf_k"])
        self.reference_boost = float(retrieval["reference_boost"])
        self.title_boost = float(retrieval.get("title_boost", 1.5))

        chunks_path = self.cfg["paths"]["chunks"]
        with open(chunks_path, encoding="utf-8") as handle:
            self.chunks = [json.loads(line) for line in handle if line.strip()]
        self.by_id = {chunk["id"]: chunk for chunk in self.chunks}

        # (regulation, doc_type, number) -> chunk ids, for direct reference hits
        self.reference_index: dict[tuple[str, str, str], list[str]] = {}
        for chunk in self.chunks:
            key = (chunk["regulation"], chunk["doc_type"], str(chunk["number"]))
            self.reference_index.setdefault(key, []).append(chunk["id"])

        self.bm25_corpus = [
            tokenize(f"{chunk['citation_label']} {chunk['title']} {chunk['text']}")
            for chunk in self.chunks
        ]
        # heading words, used for the field-style title bonus below
        self.title_tokens = {
            chunk["id"]: set(tokenize(chunk["title"])) for chunk in self.chunks
        }
        self.bm25 = BM25Okapi(self.bm25_corpus)
        self.bm25_ids = [chunk["id"] for chunk in self.chunks]

        self.model = TextEmbedding(model_name=self.cfg["embeddings"]["model"])
        self.client = chromadb.PersistentClient(
            path=self.cfg["paths"]["chroma_dir"],
            settings=Settings(anonymized_telemetry=False),
        )
        try:
            self.collection = self.client.get_collection(
                self.cfg["paths"]["collection"], embedding_function=None
            )
        except Exception as exc:
            raise SystemExit(
                "Chroma collection not found - run `python index.py` first. "
                f"({exc})"
            )

    # --- rankers ---------------------------------------------------------
    def _dense(self, query: str) -> tuple[list[str], dict[str, float]]:
        vector = next(iter(self.model.query_embed([query]))).tolist()
        result = self.collection.query(
            query_embeddings=[vector],
            n_results=self.dense_k,
            include=["distances"],
        )
        ids = result["ids"][0]
        distances = result["distances"][0]
        return ids, dict(zip(ids, distances))

    def _sparse(self, query: str) -> list[str]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        keep = [index for index in ranked[: self.bm25_k] if scores[index] > 0]
        return [self.bm25_ids[index] for index in keep]

    def _reference_ids(self, reference: Reference) -> list[str]:
        regulations = [reference.regulation] if reference.regulation else ["AI_ACT", "GDPR"]
        ids: list[str] = []
        for regulation in regulations:
            for chunk_id in self.reference_index.get(
                (regulation, reference.doc_type, reference.number), []
            ):
                if reference.paragraph is None:
                    ids.append(chunk_id)
                    continue
                paragraph = self.by_id[chunk_id]["paragraph"]
                if paragraph == reference.paragraph:
                    ids.append(chunk_id)
                elif paragraph and "-" in paragraph:
                    low, _, high = paragraph.partition("-")
                    if low.isdigit() and high.isdigit() and int(low) <= int(reference.paragraph) <= int(high):
                        ids.append(chunk_id)
        return ids

    # --- fusion ----------------------------------------------------------
    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        top_k = int(top_k or self.top_k)
        references = detect_references(query)
        dense_ids, distances = self._dense(query)
        sparse_ids = self._sparse(query)

        hits: dict[str, Hit] = {}

        def touch(chunk_id: str) -> Hit:
            if chunk_id not in hits:
                hits[chunk_id] = Hit(chunk=self.by_id[chunk_id], rrf_score=0.0)
            return hits[chunk_id]

        for rank, chunk_id in enumerate(dense_ids, start=1):
            if chunk_id not in self.by_id:
                continue
            hit = touch(chunk_id)
            hit.dense_rank = rank
            hit.dense_distance = distances.get(chunk_id)
            hit.rrf_score += 1.0 / (self.rrf_k + rank)

        for rank, chunk_id in enumerate(sparse_ids, start=1):
            hit = touch(chunk_id)
            hit.bm25_rank = rank
            hit.rrf_score += 1.0 / (self.rrf_k + rank)

        # An explicit reference is added to the candidate set even when neither
        # ranker surfaced it, and its bonus exceeds the maximum possible RRF
        # (2/(k+1)), so the named provision always reaches the top.
        for reference in references:
            for chunk_id in self._reference_ids(reference):
                hit = touch(chunk_id)
                hit.boosted = True
                hit.rrf_score += self.reference_boost / (self.rrf_k + 1)

        # Title overlap, the cheap equivalent of BM25F field weighting. RRF
        # rewards consensus, so a provision ranked #9 by dense alone loses to a
        # recital ranked mid-table by both - e.g. "what makes an AI system
        # high-risk" dropped Art. 6 below Recital 93. A chunk whose heading
        # carries the query's words ("Classification rules for high-risk AI
        # systems") is the provision that answers the question.
        query_tokens = set(tokenize(query))
        for chunk_id, hit in hits.items():
            hit.score = hit.rrf_score
            if query_tokens:
                overlap = len(query_tokens & self.title_tokens.get(chunk_id, set())) / len(query_tokens)
                hit.title_overlap = overlap
                hit.score += self.title_boost / (self.rrf_k + 1) * overlap

        ordered = sorted(
            hits.values(),
            key=lambda hit: (-hit.score, hit.dense_rank or 10**6, hit.chunk["id"]),
        )[:top_k]
        rows = [hit.as_dict() for hit in ordered]
        for row in rows:
            row["references_detected"] = [reference.describe() for reference in references]
        return rows


def format_hit(rank: int, row: dict[str, Any], width: int = 150) -> str:
    flags = []
    if row["reference_boosted"]:
        flags.append("REF-BOOST")
    if row["title_overlap"]:
        flags.append(f"title={row['title_overlap']:.2f}")
    dense = "-" if row["dense_rank"] is None else str(row["dense_rank"])
    sparse = "-" if row["bm25_rank"] is None else str(row["bm25_rank"])
    snippet = row["text"][:width].replace("\n", " ")
    return (
        f"  #{rank} {row['citation_label']:<22} [{row['id']}] score={row['score']:.4f} "
        f"(dense={dense}, bm25={sparse}) {','.join(flags)}\n"
        f"      {snippet}{'...' if len(row['text']) > width else ''}"
    )


def main(argv: Iterable[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Hybrid retrieval over the legal corpus.")
    parser.add_argument("query", nargs="*", help="the question")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--demo", action="store_true", help="run the 5 checkpoint queries")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(list(argv) if argv is not None else None)

    retriever = Retriever(args.config, top_k=args.top_k)

    if args.demo:
        queries = DEMO_QUERIES
    elif args.query:
        queries = [" ".join(args.query)]
    else:
        parser.error("give a query, or --demo")

    for query in queries:
        rows = retriever.search(query)
        if args.json:
            print(json.dumps({"query": query, "results": rows}, ensure_ascii=False, indent=2))
            continue
        references = rows[0]["references_detected"] if rows else []
        print(f"\nQ: {query}")
        print(f"   references detected: {references or 'none'}")
        print(
            f"   top-{len(rows)} by RRF (k={retriever.rrf_k}, "
            f"ref_boost={retriever.reference_boost}, title_boost={retriever.title_boost}):"
        )
        for index, row in enumerate(rows, start=1):
            print(format_hit(index, row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

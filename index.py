#!/usr/bin/env python3
"""Phase 2 - embed the corpus and persist it in a local Chroma collection.

Vectors come from fastembed (ONNX, CPU only, no PyTorch) using
``BAAI/bge-small-en-v1.5`` at 384 dimensions, matching ``config.yaml``. The
collection is created with ``embedding_function=None`` because vectors are
always supplied by this file - Chroma's own default ONNX MiniLM is never used,
so what is stored is exactly what ``retrieve.py`` queries.

What is embedded: ``citation_label + title + body``. Article numbers and titles
("AI Act, Art. 6(2) - Classification rules for high-risk AI systems") never
appear in the body text, so embedding the body alone makes a query like
"Article 6(2)" unmatchable. The stored ``documents`` field stays the raw body
so nothing downstream quotes the synthetic prefix.

Usage
-----
    python index.py                 # rebuild the collection from scratch
    python index.py --if-missing    # build only when it is absent/short
    python index.py --check         # verify the stored count, build nothing
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Iterable

import chromadb
import yaml
from chromadb.config import Settings
from fastembed import TextEmbedding

UPSERT_BATCH = 128
SANITY_QUERIES = (
    "classification of an AI system as high-risk",
    "data protection impact assessment",
    "transparency obligations for AI systems interacting with people",
)


def load_config(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_chunks(path: str) -> list[dict[str, Any]]:
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing - run `python ingest.py` first")
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def embedding_text(chunk: dict[str, Any]) -> str:
    """Citation + title + body: the prefix is what makes article numbers findable."""
    return f"{chunk['citation_label']} - {chunk['title']}\n{chunk['text']}"


def chroma_metadata(chunk: dict[str, Any]) -> dict[str, Any]:
    """Chroma metadata must be str/int/float/bool - no None values."""
    return {
        "regulation": chunk["regulation"],
        "regulation_label": chunk["regulation_label"],
        "doc_type": chunk["doc_type"],
        "number": str(chunk["number"]),
        "paragraph": chunk["paragraph"] or "",
        "title": chunk["title"],
        "chapter": chunk["chapter"],
        "citation_label": chunk["citation_label"],
        "source_url": chunk["source_url"],
        "retrieved_at": chunk["retrieved_at"],
    }


def get_client(cfg: dict[str, Any]) -> chromadb.api.ClientAPI:
    os.makedirs(cfg["paths"]["chroma_dir"], exist_ok=True)
    return chromadb.PersistentClient(
        path=cfg["paths"]["chroma_dir"],
        settings=Settings(anonymized_telemetry=False),
    )


def collection_count(client: Any, name: str) -> int:
    try:
        return client.get_collection(name, embedding_function=None).count()
    except Exception:
        return 0


def embed_texts(model: TextEmbedding, texts: list[str], batch_size: int) -> list[list[float]]:
    """Embed in this process, one batch at a time.

    ``parallel`` is deliberately left at its default (None = single process,
    onnxruntime threading). fastembed documents ``parallel=0`` as "use all
    available cores", which on Windows means spawning one process per core with
    the *spawn* start method; those children re-import the entry module and the
    run hangs instead of speeding up. ORT's own thread pool is enough for ~1.5k
    chunks.
    """
    vectors: list[list[float]] = []
    total = len(texts)
    for index, vector in enumerate(model.embed(texts, batch_size=batch_size), start=1):
        vectors.append(vector.tolist())
        if index % 256 == 0 or index == total:
            print(f"[index] embedded {index}/{total}", flush=True)
    return vectors


def build(cfg: dict[str, Any], chunks: list[dict[str, Any]]) -> int:
    client = get_client(cfg)
    name = cfg["paths"]["collection"]

    try:
        client.delete_collection(name)
        print(f"[index] dropped existing collection '{name}'")
    except Exception:
        pass

    collection = client.create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )

    model = TextEmbedding(model_name=cfg["embeddings"]["model"])
    dims = int(cfg["embeddings"]["dimensions"])
    batch_size = int(cfg["embeddings"]["batch_size"])

    started = time.time()
    texts = [embedding_text(chunk) for chunk in chunks]
    print(f"[index] embedding {len(texts)} chunks with {cfg['embeddings']['model']}", flush=True)
    vectors = embed_texts(model, texts, batch_size)

    if len(vectors) != len(chunks):
        raise SystemExit(f"expected {len(chunks)} vectors, got {len(vectors)}")
    if len(vectors[0]) != dims:
        raise SystemExit(
            f"{cfg['embeddings']['model']} produced {len(vectors[0])}-d vectors, "
            f"config expects {dims}. Fix config.yaml or the model name."
        )

    for start in range(0, len(chunks), UPSERT_BATCH):
        window = chunks[start : start + UPSERT_BATCH]
        collection.upsert(
            ids=[chunk["id"] for chunk in window],
            embeddings=vectors[start : start + UPSERT_BATCH],
            documents=[chunk["text"] for chunk in window],
            metadatas=[chroma_metadata(chunk) for chunk in window],
        )

    elapsed = time.time() - started
    stored = collection.count()
    print(
        f"[index] embedded {len(chunks)} chunks in {elapsed:.1f}s "
        f"({len(chunks) / max(elapsed, 0.001):.0f} chunks/s, {dims}-d, cosine)"
    )
    print(f"[index] chroma dir={cfg['paths']['chroma_dir']} collection={name} count={stored}")
    print(f"[index] collection metadata={collection.metadata}")

    if stored != len(chunks):
        raise SystemExit(f"collection count {stored} != chunk count {len(chunks)}")

    # Sanity: a dense-only lookup must land on the expected kind of provision.
    embeddings = model.query_embed(list(SANITY_QUERIES))
    for query, vector in zip(SANITY_QUERIES, embeddings):
        result = collection.query(
            query_embeddings=[vector.tolist()],
            n_results=3,
            include=["metadatas", "distances"],
        )
        metas = result["metadatas"][0]
        distances = result["distances"][0]
        top = ", ".join(
            f"{meta['citation_label']} ({distance:.3f})"
            for meta, distance in zip(metas, distances)
        )
        print(f"[index] probe: {query!r} -> {top}")

    return 0


def main(argv: Iterable[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Build the Chroma vector index.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--chunks", default=None, help="override paths.chunks")
    parser.add_argument("--if-missing", action="store_true", help="skip when the collection is complete")
    parser.add_argument("--check", action="store_true", help="report the stored count and exit")
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = load_config(args.config)
    chunks_path = args.chunks or cfg["paths"]["chunks"]
    chunks = load_chunks(chunks_path)
    client = get_client(cfg)
    name = cfg["paths"]["collection"]

    if args.check:
        stored = collection_count(client, name)
        print(f"collection={name} count={stored} chunks={len(chunks)} match={stored == len(chunks)}")
        return 0 if stored == len(chunks) else 1

    if args.if_missing:
        stored = collection_count(client, name)
        if stored == len(chunks):
            print(f"[index] collection already holds {stored} chunks - nothing to do")
            return 0

    return build(cfg, chunks)


if __name__ == "__main__":
    raise SystemExit(main())

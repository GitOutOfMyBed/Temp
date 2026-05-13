#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import chromadb

try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:  # pragma: no cover - import error is runtime-only
    raise RuntimeError("Install sentence-transformers to run this sample.") from exc


SAMPLE_DOCS: list[dict[str, str]] = [
    {
        "id": "doc-1",
        "source": "overview",
        "text": "Chroma is a vector database for storing embeddings and doing similarity search.",
    },
    {
        "id": "doc-2",
        "source": "offline",
        "text": "Local sentence-transformers models can generate embeddings without internet access.",
    },
    {
        "id": "doc-3",
        "source": "persistence",
        "text": "Chroma can persist collections on disk so you can reuse them across runs.",
    },
    {
        "id": "doc-4",
        "source": "querying",
        "text": "A query embedding is compared against stored document embeddings to rank the closest matches.",
    },
    {
        "id": "doc-5",
        "source": "workflow",
        "text": "A small self-contained sample can embed a few local docs, store them in Chroma, and print the top matches.",
    },
]


def default_model_path() -> Path:
    env_path = os.getenv("CHROMA_MODEL_PATH", "").strip()
    if env_path:
        return Path(env_path).expanduser().resolve()
    return (Path(__file__).resolve().parent / "embeddings" / "all-MiniLM-L6-v2").resolve()


def embed_texts(model: SentenceTransformer, texts: list[str]) -> list[list[float]]:
    embeddings = model.encode(texts, normalize_embeddings=True)
    return [embedding.tolist() for embedding in embeddings]


def get_collection(client: Any, name: str) -> Any:
    existing = {collection.name for collection in client.list_collections()}
    if name in existing:
        client.delete_collection(name)
    return client.create_collection(name=name, metadata={"hnsw:space": "cosine"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-contained Chroma sample run.")
    parser.add_argument("--query", default="How do I search for similar documents offline?")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--collection", default="sample_chroma_docs")
    parser.add_argument("--persist-dir", default="", help="Optional local Chroma directory.")
    parser.add_argument("--model-path", default=str(default_model_path()))
    args = parser.parse_args()

    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = SentenceTransformer(str(model_path))

    if args.persist_dir:
        client = chromadb.PersistentClient(path=args.persist_dir)
    else:
        client = chromadb.EphemeralClient()

    collection = get_collection(client, args.collection)

    texts = [row["text"] for row in SAMPLE_DOCS]
    embeddings = embed_texts(model, texts)
    query_embedding = embed_texts(model, [args.query])[0]

    collection.add(
        ids=[row["id"] for row in SAMPLE_DOCS],
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"source": row["source"]} for row in SAMPLE_DOCS],
    )

    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(args.top_k, len(SAMPLE_DOCS)),
        include=["documents", "distances", "metadatas"],
    )

    docs = result["documents"][0]
    distances = result["distances"][0]
    metas = result["metadatas"][0]

    print("=== Self-contained Chroma sample ===")
    print(f"Model: {model_path}")
    print(f"Collection: {args.collection}")
    print(f"Query: {args.query}\n")
    print("Top matches:")
    for index, (doc, distance, meta) in enumerate(zip(docs, distances, metas), start=1):
        score = 1 - float(distance)
        print(f"{index}. score={score:.3f} source={meta['source']}")
        print(f"   {doc}")

    print("\nRaw result:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

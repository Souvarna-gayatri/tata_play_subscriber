"""Local policy retrieval and grounded-answer evaluation."""

import os
import re
from pathlib import Path
from uuid import uuid4

os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions

import mock_llm
from llm_client import call_llm


ROOT = Path(__file__).resolve().parent
POLICIES_DIR = ROOT / "data" / "policies"
EVALUATION_PATH = ROOT / "data" / "raw" / "policy_eval.csv"
OUTPUT_PATH = ROOT / "outputs" / "rag_eval.csv"
FALLBACK = "I don't have enough information to answer that."
REJECTION_THRESHOLD = 0.32
_client = None
_embedding = None
_collection = None


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text at fixed character offsets without redundant tail chunks."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Chunk size must be positive and overlap must be smaller.")
    return [
        text[start : start + size]
        for start in range(0, len(text), size - overlap)
        if start + overlap < len(text)
    ]


def build_collection(size: int = 400, overlap: int = 60):
    """Build an in-memory cosine collection of policy chunks."""
    global _client, _embedding
    if _client is None:
        _client = chromadb.Client()
    if _embedding is None:
        _embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    collection = _client.create_collection(
        name=f"policies-{uuid4().hex}",
        embedding_function=_embedding,
        metadata={"hnsw:space": "cosine"},
    )
    ids, documents, metadatas = [], [], []
    for path in sorted(POLICIES_DIR.glob("*.txt")):
        for index, chunk in enumerate(
            chunk_text(path.read_text(encoding="utf-8"), size, overlap)
        ):
            ids.append(f"{path.name}:{index}")
            documents.append(chunk)
            metadatas.append({"source": path.name, "chunk": index})
    if not documents:
        raise ValueError("No policy chunks found.")
    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return collection


def retrieve(query: str, k: int = 3) -> list[dict]:
    """Return policy sources, cosine similarities and text for the nearest chunks."""
    global _collection
    if k <= 0:
        raise ValueError("k must be positive.")
    if _collection is None:
        _collection = build_collection()
    result = _collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "source": metadata["source"],
            "similarity": 1.0 - distance,
            "text": text,
        }
        for metadata, distance, text in zip(
            result["metadatas"][0], result["distances"][0], result["documents"][0]
        )
    ]


def answer(question: str) -> str | tuple[str, list[str]]:
    """Reject low-similarity questions or answer using retrieved policy context."""
    chunks = retrieve(question)
    if not chunks:
        raise ValueError("No policy chunks retrieved.")
    if chunks[0]["similarity"] < REJECTION_THRESHOLD:
        return FALLBACK
    context = "\n\n".join(f"[{chunk['source']}]\n{chunk['text']}" for chunk in chunks)
    text = call_llm(
        [
            {
                "role": "system",
                "content": (
                    "POLICY ASSISTANT. Answer using only the context below. "
                    "If it is insufficient, say you do not have enough information."
                ),
            },
            {"role": "user", "content": f"CONTEXT:\n{context}\nQUESTION:\n{question}"},
        ]
    )
    return text, [chunk["source"] for chunk in chunks]


def keyword_source(question: str, policies: dict[str, str]) -> str:
    """Choose the policy sharing the most non-stopword tokens with the question."""
    words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    return max(
        sorted(policies),
        key=lambda name: len(
            words & (set(re.findall(r"[a-z]+", policies[name].lower())) - mock_llm.STOP)
        ),
    )


def contains_fact(text: str, fact: str) -> bool:
    """Compare facts ignoring case and whitespace introduced by chunk boundaries."""
    return " ".join(fact.lower().split()) in " ".join(text.lower().split())


def main() -> None:
    """Evaluate the two chunk sizes and save the 400-character RAG results."""
    global _collection
    if os.environ.get("LLM_MODE", "mock").lower() != "mock":
        raise ValueError("Policy evaluation requires LLM_MODE=mock.")
    policies = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(POLICIES_DIR.glob("*.txt"))
    }
    questions = pd.read_csv(EVALUATION_PATH).fillna("")
    _collection = build_collection()
    print("400/60 chunks:", _collection.count())
    print("Chunk counts:", {name: len(chunk_text(text)) for name, text in policies.items()})
    mock_llm.reset()
    records = []
    expected_top3 = 0
    for row in questions.itertuples(index=False):
        chunks = retrieve(row.question)
        result = answer(row.question)
        grounded = result if isinstance(result, str) else result[0]
        ungrounded = call_llm(
            [
                {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
                {"role": "user", "content": row.question},
            ]
        )
        hit = bool(row.expected_file) and any(
            chunk["source"] == row.expected_file for chunk in chunks
        )
        if row.expected_fact and any(
            contains_fact(chunk["text"], row.expected_fact) for chunk in chunks
        ):
            expected_top3 += 1
        records.append(
            {
                "question": row.question,
                "expected_file": row.expected_file,
                "top1_source": chunks[0]["source"],
                "top1_similarity": chunks[0]["similarity"],
                "hit_at_3": hit,
                "grounded_answer": grounded,
                "ungrounded_answer": ungrounded,
                "expected_fact": row.expected_fact,
            }
        )
    results = pd.DataFrame(records)
    answerable = results[results["expected_file"] != ""]
    unanswerable = results[results["expected_file"] == ""]
    baseline = sum(
        keyword_source(row.question, policies) == row.expected_file
        for row in questions.itertuples(index=False)
        if row.expected_file
    )
    correct_answers = sum(
        contains_fact(row.grounded_answer, row.expected_fact)
        for row in answerable.itertuples(index=False)
    )
    print("Top-3 file hits:", int(answerable["hit_at_3"].sum()), "/", len(answerable))
    print(
        "Top-1 file hits:",
        int((answerable["top1_source"] == answerable["expected_file"]).sum()),
        "/",
        len(answerable),
    )
    print("Answerable top-1 similarities:", answerable["top1_similarity"].tolist())
    print("Unanswerable similarities:")
    print(unanswerable[["question", "top1_similarity"]].to_string(index=False))
    print("Keyword top-1 correct:", baseline, "/", len(answerable))
    print("400/60 facts in top 3:", expected_top3, "/", len(answerable))
    print("400/60 grounded facts:", correct_answers, "/", len(answerable))
    print("Unanswerable fallbacks:", int((unanswerable["grounded_answer"] == FALLBACK).sum()))
    print("Ungrounded unique answers:", results["ungrounded_answer"].unique().tolist())
    results.drop(columns="expected_fact").to_csv(OUTPUT_PATH, index=False)
    print("Saved evaluation:", OUTPUT_PATH)

    _collection = build_collection(size=200, overlap=30)
    print("\n200/30 chunks:", _collection.count())
    mock_llm.reset()
    small_facts = 0
    small_answers = 0
    for row in questions.itertuples(index=False):
        if not row.expected_fact:
            continue
        chunks = retrieve(row.question)
        small_facts += any(
            contains_fact(chunk["text"], row.expected_fact) for chunk in chunks
        )
        result = answer(row.question)
        text = result if isinstance(result, str) else result[0]
        small_answers += contains_fact(text, row.expected_fact)
    print("200/30 facts in top 3:", small_facts, "/", len(answerable))
    print("200/30 grounded facts:", small_answers, "/", len(answerable))


if __name__ == "__main__":
    main()

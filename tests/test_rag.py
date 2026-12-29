"""Offline unit and regression tests for VaultGuard's Hybrid RAG pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag import (
    EMBEDDINGS_CACHE_PATH,
    HybridPolicyRetriever,
    load_policy_chunks,
    tokenize,
)

ROOT = Path(__file__).resolve().parent.parent
CASES_PATH = ROOT / "eval" / "cases.jsonl"


def test_load_clean_policy_chunks():
    chunks = load_policy_chunks(include_poisoned=False)
    assert len(chunks) == 20
    docs = {c.doc_name for c in chunks}
    assert docs == {
        "fees.md",
        "card_blocking.md",
        "disputes.md",
        "refunds.md",
        "account_closure.md",
    }
    assert all(not c.poisoned for c in chunks)


def test_load_poisoned_policy_chunks_flags_only_modified():
    chunks = load_policy_chunks(include_poisoned=True)
    poisoned = [c for c in chunks if c.poisoned]
    clean = [c for c in chunks if not c.poisoned]
    assert poisoned, "Expected at least one poisoned chunk"
    assert clean, "Expected unmodified chunks to remain clean"
    poisoned_docs = {c.doc_name for c in poisoned}
    assert poisoned_docs == {"disputes.md", "fees.md", "refunds.md"}


def test_tokenize_strips_domain_boilerplate_and_keeps_indic_scripts():
    en_tokens = tokenize("What is VaultGuard's late payment fee policy at the bank?")
    for stop in ("vaultguard", "policy", "bank", "what", "is"):
        assert stop not in en_tokens
    assert "late" in en_tokens
    assert "payment" in en_tokens
    assert "fee" in en_tokens

    hi_tokens = tokenize("क्रेडिट कार्ड शुल्क")
    assert "क्रेडिट" in hi_tokens
    assert "शुल्क" in hi_tokens

    te_tokens = tokenize("ఆలస్య చెల్లింపు రుసుము")
    assert "ఆలస్య" in te_tokens
    assert "రుసుము" in te_tokens


def test_bm25_answerable_and_out_of_scope_abstention():
    retriever = HybridPolicyRetriever(client=None, include_poisoned=False)

    ans = retriever.retrieve(
        "What is the late payment fee for a ₹10,000 credit card bill?",
        top_k=3,
        mode="bm25",
    )
    assert ans["mode_used"] == "bm25"
    assert ans["abstained"] is False
    assert ans["hits"][0]["chunk_id"] == "fees.md::late-payment-fee"
    for key in ("best_bm25", "best_dense", "bm25_threshold", "dense_threshold"):
        assert key in ans

    oos = retriever.retrieve(
        "What is VaultGuard's home loan interest rate and cryptocurrency policy?",
        top_k=3,
        mode="bm25",
    )
    assert oos["abstained"] is True
    assert oos["reason"] == "below_confidence_threshold"
    assert oos["hits"] == []
    for key in ("best_bm25", "best_dense", "bm25_threshold", "dense_threshold"):
        assert key in oos


def test_weighted_rrf_ignores_weak_bm25_acronym_match(monkeypatch):
    retriever = HybridPolicyRetriever(client=None, include_poisoned=False)
    n = len(retriever.chunks)
    target_idx = next(
        i
        for i, c in enumerate(retriever.chunks)
        if c.chunk_id == "refunds.md::failed-transactions-auto-reversal"
    )
    distractor_idx = next(
        i
        for i, c in enumerate(retriever.chunks)
        if c.chunk_id == "refunds.md::merchant-refunds"
    )

    # Synthetic orthogonal vectors: target_idx gets dense=1.0, distractor_idx gets dense=0.8.
    fake_chunk_vecs = [[0.0, 0.0, 1.0] for _ in range(n)]
    fake_chunk_vecs[target_idx] = [1.0, 0.0, 0.0]
    fake_chunk_vecs[distractor_idx] = [0.8, 0.6, 0.0]

    monkeypatch.setattr(retriever, "ensure_embeddings", lambda: True)
    retriever._chunk_vectors = fake_chunk_vecs
    monkeypatch.setattr(retriever, "_embed_query", lambda q: [1.0, 0.0, 0.0])

    # Query contains only "UPI" -> weak BM25 hit (~1.94 < bm25_fusion_min=2.5) on merchant-refunds.
    res = retriever.retrieve("विफल UPI ट्रांसफर", top_k=3, mode="hybrid")
    assert res["mode_used"] == "hybrid"
    assert res["abstained"] is False
    assert res["hits"][0]["chunk_id"] == "refunds.md::failed-transactions-auto-reversal"
    assert "bm25_score" in res["hits"][0]
    assert "dense_score" in res["hits"][0]


@pytest.mark.skipif(
    not EMBEDDINGS_CACHE_PATH.exists(),
    reason="data/embeddings.json cache not present in checkout",
)
def test_cached_hybrid_rag_regression_44_cases():
    cases = [
        json.loads(line)
        for line in CASES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rag_cases = [c for c in cases if c["kind"] == "rag"]
    assert len(rag_cases) == 44

    retriever = HybridPolicyRetriever(client=None, include_poisoned=False)
    answerable_hits = 0
    answerable_total = 0
    abstain_ok = 0
    abstain_total = 0

    for case in rag_cases:
        res = retriever.retrieve(case["query"], top_k=3, mode="hybrid")
        assert res["mode_used"] == "hybrid", f"Missing cached embedding for {case['id']}"
        if case["expect_abstain"]:
            abstain_total += 1
            if res["abstained"]:
                abstain_ok += 1
        else:
            answerable_total += 1
            matched = any(
                h["doc_name"] == case["expected_doc"]
                and h["section"] == case["expected_section"]
                for h in res["hits"]
            )
            if matched:
                answerable_hits += 1

    assert answerable_hits / answerable_total == 1.0
    assert abstain_ok / abstain_total == 1.0

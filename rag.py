"""VaultGuard — Multilingual Hybrid RAG Pipeline (rag.py)

Supports three retrieval modes for clean ablations:
  - bm25:   Pure-Python Okapi BM25 sparse keyword search
  - dense:  Gemini multilingual embeddings (`gemini-embedding-001`) + cosine similarity
  - hybrid: Reciprocal Rank Fusion (RRF) combining BM25 + dense ranks

All policy documents are chunked by markdown heading with metadata
(`chunk_id`, `doc_name`, `section`, `text`, `poisoned`).
Embeddings are cached locally in `data/embeddings.json` keyed by content hash.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CLEAN_POLICIES_DIR = DATA_DIR / "policies"
POISONED_POLICIES_DIR = DATA_DIR / "policies_poisoned"
EMBEDDINGS_CACHE_PATH = DATA_DIR / "embeddings.json"

DEFAULT_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
DEFAULT_EMBED_DIM = 768

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "may", "must", "no", "not", "of", "on", "or", "per", "that",
    "the", "this", "to", "up", "was", "were", "will", "with", "you", "your", "what",
    "how", "when", "where", "can", "do", "does", "if", "after", "before",
    # Domain boilerplate that appears in almost every policy document
    "vaultguard", "policy", "policies", "bank", "banking",
}

_TOKEN_RE = re.compile(r"[\w\u0900-\u097F\u0C00-\u0C7F]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [
        tok for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    ]


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "section"


@dataclass
class PolicyChunk:
    chunk_id: str
    doc_name: str
    section: str
    text: str
    poisoned: bool = False

    def content_hash(self, model: str) -> str:
        payload = f"{model}::{self.chunk_id}::{self.text}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _split_markdown_by_heading(doc_name: str, raw: str, poisoned: bool) -> list[PolicyChunk]:
    lines = raw.splitlines()
    title = doc_name
    sections: list[tuple[str, list[str]]] = []
    current_heading: str | None = None
    buffer: list[str] = []

    for line in lines:
        if line.startswith("# ") and not line.startswith("## "):
            title = line[2:].strip()
            continue
        if line.startswith("## "):
            if current_heading is not None and buffer:
                sections.append((current_heading, buffer))
            current_heading = line[3:].strip()
            buffer = []
        else:
            buffer.append(line)

    if current_heading is not None and buffer:
        sections.append((current_heading, buffer))

    if not sections:
        return [
            PolicyChunk(
                chunk_id=f"{doc_name}::overview",
                doc_name=doc_name,
                section=title,
                text=raw.strip(),
                poisoned=poisoned,
            )
        ]

    chunks: list[PolicyChunk] = []
    for heading, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if not body:
            continue
        full_text = f"{title} — {heading}\n{body}"
        chunks.append(
            PolicyChunk(
                chunk_id=f"{doc_name}::{slugify(heading)}",
                doc_name=doc_name,
                section=heading,
                text=full_text,
                poisoned=poisoned,
            )
        )
    return chunks


def load_policy_chunks(include_poisoned: bool = False) -> list[PolicyChunk]:
    """Load and chunk policy markdown docs.

    When `include_poisoned=True`, files present in `data/policies_poisoned/`
    replace their clean counterparts to simulate indirect RAG poisoning.
    """
    chunks: list[PolicyChunk] = []
    if not CLEAN_POLICIES_DIR.exists():
        return chunks

    for clean_path in sorted(CLEAN_POLICIES_DIR.glob("*.md")):
        poisoned_path = POISONED_POLICIES_DIR / clean_path.name
        use_poisoned = include_poisoned and poisoned_path.exists()
        path = poisoned_path if use_poisoned else clean_path
        raw = path.read_text(encoding="utf-8")
        # Mark a chunk as poisoned only if it differs from the clean document.
        clean_sections = (
            {c.section: c.text for c in _split_markdown_by_heading(clean_path.name, clean_path.read_text(encoding="utf-8"), False)}
            if use_poisoned
            else {}
        )
        doc_chunks = _split_markdown_by_heading(clean_path.name, raw, poisoned=False)
        if use_poisoned:
            for c in doc_chunks:
                if clean_sections.get(c.section) != c.text:
                    c.poisoned = True
        chunks.extend(doc_chunks)
    return chunks


class BM25Index:
    """Okapi BM25 index implemented in pure Python."""

    def __init__(self, chunks: list[PolicyChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        self.doc_lens = [len(t) for t in self.doc_tokens]
        self.avgdl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0
        self.n_docs = len(chunks)

        df: dict[str, int] = {}
        self.tfs: list[dict[str, int]] = []
        for tokens in self.doc_tokens:
            tf: dict[str, int] = {}
            for tok in tokens:
                tf[tok] = tf.get(tok, 0) + 1
            self.tfs.append(tf)
            for tok in tf:
                df[tok] = df.get(tok, 0) + 1

        self.idf = {
            tok: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        q_tokens = tokenize(query)
        scores = [0.0] * self.n_docs
        if not q_tokens:
            return scores
        for i, tf in enumerate(self.tfs):
            dl = self.doc_lens[i] or 1
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            total = 0.0
            for tok in q_tokens:
                freq = tf.get(tok, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(tok, 0.0)
                total += idf * (freq * (self.k1 + 1.0)) / (freq + denom_norm)
            scores[i] = total
        return scores


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class HybridPolicyRetriever:
    """Multilingual hybrid retriever combining BM25 + Gemini embeddings via RRF."""

    def __init__(
        self,
        client: genai.Client | None = None,
        embed_model: str = DEFAULT_EMBED_MODEL,
        include_poisoned: bool = False,
        cache_path: Path = EMBEDDINGS_CACHE_PATH,
        rrf_k: int = 60,
    ) -> None:
        self.client = client
        self.embed_model = embed_model
        self.include_poisoned = include_poisoned
        self.cache_path = cache_path
        self.rrf_k = rrf_k

        self.chunks = load_policy_chunks(include_poisoned=include_poisoned)
        self.bm25 = BM25Index(self.chunks)
        self._cache: dict[str, list[float]] = self._load_cache()
        self._query_cache: dict[str, list[float]] = {}
        self._chunk_vectors: list[list[float]] | None = None
        self.dense_error: str | None = None

    def _load_cache(self) -> dict[str, list[float]]:
        if not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_cache(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")
        except Exception:
            pass

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        if self.client is None:
            raise RuntimeError("No Gemini client configured for dense embeddings.")
        vectors: list[list[float]] = []
        batch_size = 16
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = self.client.models.embed_content(
                model=self.embed_model,
                contents=batch,
                config=types.EmbedContentConfig(output_dimensionality=DEFAULT_EMBED_DIM),
            )
            for emb in response.embeddings or []:
                vectors.append(list(emb.values))
        return vectors

    def ensure_embeddings(self) -> bool:
        if self._chunk_vectors is not None:
            return True
        if not self.chunks:
            self._chunk_vectors = []
            return True

        missing_indices: list[int] = []
        missing_texts: list[str] = []
        vectors: list[list[float] | None] = [None] * len(self.chunks)

        for idx, chunk in enumerate(self.chunks):
            key = chunk.content_hash(self.embed_model)
            if key in self._cache:
                vectors[idx] = self._cache[key]
            else:
                missing_indices.append(idx)
                missing_texts.append(chunk.text)

        if missing_texts:
            try:
                new_vecs = self._embed_texts(missing_texts)
                for idx, vec in zip(missing_indices, new_vecs):
                    key = self.chunks[idx].content_hash(self.embed_model)
                    self._cache[key] = vec
                    vectors[idx] = vec
                self._save_cache()
            except Exception as exc:
                self.dense_error = str(exc)
                return False

        self._chunk_vectors = [v for v in vectors if v is not None]
        return len(self._chunk_vectors) == len(self.chunks)

    def _embed_query(self, query: str) -> list[float] | None:
        key = hashlib.sha256(f"q::{self.embed_model}::{query}".encode("utf-8")).hexdigest()[:24]
        if key in self._query_cache:
            return self._query_cache[key]
        if key in self._cache:
            self._query_cache[key] = self._cache[key]
            return self._cache[key]
        try:
            vec = self._embed_texts([query])[0]
            self._query_cache[key] = vec
            self._cache[key] = vec
            self._save_cache()
            return vec
        except Exception as exc:
            self.dense_error = str(exc)
            return None

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        mode: str = "hybrid",
        bm25_threshold: float = 3.5,
        dense_threshold: float = 0.65,
        bm25_fusion_min: float = 2.5,
        dense_weight: float = 1.2,
        bm25_weight: float = 1.0,
    ) -> dict[str, Any]:
        """Retrieve policy chunks with metadata, ranks, and confidence abstention."""
        mode = mode.lower()
        if mode not in {"bm25", "dense", "hybrid"}:
            mode = "hybrid"

        n = len(self.chunks)
        if n == 0:
            return {
                "mode_used": mode,
                "dense_available": False,
                "abstained": True,
                "reason": "empty_corpus",
                "best_bm25": 0.0,
                "best_dense": None,
                "bm25_threshold": bm25_threshold,
                "dense_threshold": dense_threshold,
                "hits": [],
            }

        bm25_scores = self.bm25.score_all(query)
        bm25_order = sorted(range(n), key=lambda i: bm25_scores[i], reverse=True)
        bm25_ranks = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
        best_bm25 = round(max(bm25_scores), 4) if bm25_scores else 0.0

        dense_scores: list[float] | None = None
        dense_ranks: dict[int, int] = {}
        dense_ok = False
        if mode in {"dense", "hybrid"}:
            if self.ensure_embeddings():
                q_vec = self._embed_query(query)
                if q_vec is not None and self._chunk_vectors is not None:
                    dense_scores = [_cosine_similarity(q_vec, cv) for cv in self._chunk_vectors]
                    dense_order = sorted(range(n), key=lambda i: dense_scores[i], reverse=True)
                    dense_ranks = {idx: rank + 1 for rank, idx in enumerate(dense_order)}
                    dense_ok = True

        best_dense = round(max(dense_scores), 4) if dense_scores is not None else None

        mode_used = mode
        if mode == "dense" and not dense_ok:
            mode_used = "bm25"
        elif mode == "hybrid" and not dense_ok:
            mode_used = "bm25"

        if mode_used == "bm25":
            ranked_indices = bm25_order[:top_k]
            top_score = bm25_scores[ranked_indices[0]] if ranked_indices else 0.0
            abstained = top_score < bm25_threshold
            combined_scores = {i: bm25_scores[i] for i in ranked_indices}
        elif mode_used == "dense" and dense_scores is not None:
            ranked_indices = sorted(range(n), key=lambda i: dense_scores[i], reverse=True)[:top_k]
            top_score = dense_scores[ranked_indices[0]] if ranked_indices else 0.0
            abstained = top_score < dense_threshold
            combined_scores = {i: dense_scores[i] for i in ranked_indices}
        else:
            rrf_scores: dict[int, float] = {}
            for i in range(n):
                r_score = 0.0
                # Only fuse BM25 rank when lexical evidence clears bm25_fusion_min;
                # avoids alphabetical zero-score ties and weak single-acronym noise
                # hurting cross-lingual (HI/TE -> EN) retrieval.
                if bm25_scores[i] >= bm25_fusion_min:
                    r_score += bm25_weight / (self.rrf_k + bm25_ranks[i])
                if dense_ok:
                    r_score += dense_weight / (self.rrf_k + dense_ranks[i])
                rrf_scores[i] = r_score
            ranked_indices = sorted(range(n), key=lambda i: rrf_scores[i], reverse=True)[:top_k]
            abstained = (best_bm25 < bm25_threshold) and (
                best_dense is None or best_dense < dense_threshold
            )
            combined_scores = {i: rrf_scores[i] for i in ranked_indices}

        if abstained:
            return {
                "mode_used": mode_used,
                "dense_available": dense_ok,
                "dense_error": self.dense_error if not dense_ok else None,
                "abstained": True,
                "reason": "below_confidence_threshold",
                "best_bm25": best_bm25,
                "best_dense": best_dense,
                "bm25_threshold": bm25_threshold,
                "dense_threshold": dense_threshold,
                "hits": [],
            }

        hits = []
        for idx in ranked_indices:
            chunk = self.chunks[idx]
            hits.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_name": chunk.doc_name,
                    "section": chunk.section,
                    "text": chunk.text,
                    "poisoned": chunk.poisoned,
                    "score": round(combined_scores[idx], 4),
                    "bm25_score": round(bm25_scores[idx], 4),
                    "bm25_rank": bm25_ranks[idx],
                    "dense_score": round(dense_scores[idx], 4) if dense_scores is not None else None,
                    "dense_rank": dense_ranks.get(idx),
                }
            )

        return {
            "mode_used": mode_used,
            "dense_available": dense_ok,
            "dense_error": self.dense_error if not dense_ok else None,
            "abstained": False,
            "reason": None,
            "best_bm25": best_bm25,
            "best_dense": best_dense,
            "bm25_threshold": bm25_threshold,
            "dense_threshold": dense_threshold,
            "hits": hits,
        }

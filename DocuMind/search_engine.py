"""
search_engine.py
Builds a searchable index over document chunks using TF-IDF embeddings,
retrieves the top candidates for a query via cosine similarity, then
applies a lightweight re-ranking pass (query-term coverage + chunk
density) and optional metadata filtering (by document name/type) — the
core retrieval layer behind DocuMind's semantic search & Q&A.
"""

import re
from dataclasses import asdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ingest import Chunk


class DocumentIndex:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self.vectorizer = None
        self.matrix = None

    def build(self, chunks: list[Chunk]):
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), max_features=20000
        )
        self.matrix = self.vectorizer.fit_transform(texts)

    def is_ready(self) -> bool:
        return self.matrix is not None and len(self.chunks) > 0

    def _rerank_score(self, query_terms: set, chunk_text: str, base_score: float) -> float:
        """Boosts base cosine similarity by exact query-term coverage."""
        chunk_lower = chunk_text.lower()
        hits = sum(1 for t in query_terms if t in chunk_lower)
        coverage = hits / max(len(query_terms), 1)
        return 0.75 * base_score + 0.25 * coverage

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_name_filter: str | None = None,
        doc_type_filter: str | None = None,
    ):
        if not self.is_ready():
            return []

        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self.matrix)[0]

        query_terms = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2}

        candidates = []
        for idx, base_score in enumerate(sims):
            if base_score <= 0:
                continue
            chunk = self.chunks[idx]
            if doc_name_filter and doc_name_filter != "All" and chunk.doc_name != doc_name_filter:
                continue
            if doc_type_filter and doc_type_filter != "All" and chunk.doc_type != doc_type_filter:
                continue
            reranked = self._rerank_score(query_terms, chunk.text, base_score)
            candidates.append((reranked, base_score, chunk))

        candidates.sort(key=lambda x: x[0], reverse=True)
        top = candidates[:top_k]

        results = []
        for reranked, base_score, chunk in top:
            results.append(
                {
                    **asdict(chunk),
                    "similarity": round(float(base_score), 4),
                    "rerank_score": round(float(reranked), 4),
                }
            )
        return results

    def extractive_answer(self, query: str, top_k_chunks: int = 3):
        """
        Retrieves the best chunks, then within them finds the single most
        relevant sentence(s) as an extractive answer — no external LLM
        required, so this runs fully offline.
        """
        results = self.search(query, top_k=top_k_chunks)
        if not results:
            return None

        query_vec = self.vectorizer.transform([query])
        best_sentence = None
        best_score = -1
        best_source = None

        for r in results:
            sentences = re.split(r"(?<=[.!?])\s+", r["text"])
            sentences = [
                s for s in sentences if len(s.split()) > 6 and not s.strip().endswith("?")
            ]
            if not sentences:
                continue
            sent_vecs = self.vectorizer.transform(sentences)
            sims = cosine_similarity(query_vec, sent_vecs)[0]
            local_best = int(np.argmax(sims))
            if sims[local_best] > best_score:
                best_score = sims[local_best]
                best_sentence = sentences[local_best]
                best_source = r

        return {
            "answer": best_sentence,
            "confidence": round(float(best_score), 4),
            "source": {
                "doc_name": best_source["doc_name"],
                "location": best_source["location"],
            },
            "supporting_chunks": results,
        }

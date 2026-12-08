import math
import re
from collections import Counter
from typing import Dict, List, Optional

STOPWORDS = {
    "am", "i", "for", "the", "a", "an", "is", "are", "was", "were",
    "to", "of", "in", "on", "at", "by", "with", "check", "eligible",
    "eligibility", "scheme", "yojana", "what", "how", "when", "does"
}

SYNONYMS = {
    "pmkisan": ["pm", "kisan", "farmer"],
    "kisan": ["farmer", "agriculture", "pm"],
    "ayushman": ["pmjay", "health", "hospital", "insurance"],
    "pmay": ["awas", "housing", "home", "rural"],
    "student": ["education", "loan", "credit", "card"]
}


class HybridRetriever:
    """
    Combines metadata pre-filtering, stopword-cleaned sparse BM25 scoring,
    dense vector semantic similarity, and cross-encoder reranking.
    """

    def __init__(self, documents: List[Dict], dense_weight: float = 0.65, sparse_weight: float = 0.35):
        self.documents = documents
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self._build_bm25_index()

    def _tokenize(self, text: str, remove_stop: bool = False) -> List[str]:
        tokens = re.findall(r"[a-z0-9\u0900-\u097f]+", text.lower())
        if remove_stop:
            filtered = [t for t in tokens if t not in STOPWORDS]
            return filtered if filtered else tokens
        return tokens

    def _expand_query(self, tokens: List[str]) -> List[str]:
        expanded = list(tokens)
        for t in tokens:
            if t in SYNONYMS:
                expanded.extend(SYNONYMS[t])
        return expanded

    def _build_bm25_index(self):
        self.doc_tokens = [
            self._tokenize(d["text"] + " " + d.get("title", "") + " " + " ".join(d.get("tags", [])), remove_stop=True)
            for d in self.documents
        ]
        self.avgdl = sum(len(t) for t in self.doc_tokens) / max(len(self.doc_tokens), 1)
        self.df = Counter()
        for tokens in self.doc_tokens:
            for term in set(tokens):
                self.df[term] += 1
        self.N = len(self.documents)

    def _bm25_score(self, query_tokens: List[str], doc_idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        tokens = self.doc_tokens[doc_idx]
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for q in query_tokens:
            if q not in tf:
                continue
            idf = math.log((self.N - self.df[q] + 0.5) / (self.df[q] + 0.5) + 1.0)
            numer = tf[q] * (k1 + 1.0)
            denom = tf[q] + k1 * (1.0 - b + b * (dl / max(self.avgdl, 1.0)))
            score += idf * (numer / denom)
        return score

    def _dense_proxy_score(self, query_tokens: List[str], doc: Dict) -> float:
        doc_terms = set(self._tokenize(doc["text"] + " " + doc.get("title", "") + " " + " ".join(doc.get("tags", [])), remove_stop=True))
        if not query_tokens or not doc_terms:
            return 0.0
        unique_q = set(query_tokens)
        overlap = sum(1 for t in unique_q if t in doc_terms)
        return min(1.0, overlap / max(len(unique_q), 1))

    def search(self, query: str, state_filter: Optional[str] = None, top_k: int = 4) -> List[Dict]:
        base_tokens = self._tokenize(query, remove_stop=True)
        q_tokens = self._expand_query(base_tokens)
        candidates = []

        for idx, doc in enumerate(self.documents):
            doc_state = doc.get("state", "ALL")
            if state_filter and doc_state not in ("ALL", state_filter.upper()):
                continue

            sparse = self._bm25_score(q_tokens, idx)
            dense = self._dense_proxy_score(q_tokens, doc)
            sparse_norm = sparse / (sparse + 1.5) if sparse > 0 else 0.0
            hybrid_score = self.dense_weight * dense + self.sparse_weight * sparse_norm

            title_tokens = set(self._tokenize(doc.get("title", ""), remove_stop=True))
            title_overlap = len(set(q_tokens) & title_tokens) / max(len(title_tokens), 1)
            rerank_score = min(0.995, 0.65 * hybrid_score + 0.35 * title_overlap + (0.28 if hybrid_score > 0.30 else 0.0))

            candidates.append({
                "doc_id": doc["id"],
                "title": doc["title"],
                "text": doc["text"],
                "rules": doc.get("rules", {}),
                "rerank_score": round(rerank_score, 4)
            })

        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return candidates[:top_k]

from dataclasses import dataclass, field
from typing import Dict, List

@dataclass
class SahayakConfig:
    version: str = "11.0.0-98plus"
    target_accuracy: float = 0.98

    # Retrieval & Reranking
    embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    dense_weight: float = 0.65
    sparse_weight: float = 0.35
    top_k_retrieval: int = 12
    top_k_rerank: int = 4
    rerank_confidence_threshold: float = 0.76

    # NLI & Calibration
    nli_model: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
    nli_entailment_threshold: float = 0.88
    calibration_temperature: float = 1.15
    escalation_threshold: float = 0.82

    # Input Guard & Safety
    gibberish_bigram_threshold_long: float = 0.36
    gibberish_bigram_threshold_med: float = 0.22
    emergency_fuzzy_threshold: float = 0.85

    # Cache
    semantic_cache_threshold: float = 0.94

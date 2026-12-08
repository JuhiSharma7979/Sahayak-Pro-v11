import math
from typing import Dict, List, Optional
from config import SahayakConfig
from guards import InputGuard, SafetyGuard
from retrieval import HybridRetriever
from neuro_symbolic import SymbolicEligibilityEngine, ClaimNLIVerifier


class SahayakProV11:
    """
    Sahayak-Pro v11 (98%+ Target Architecture):
    Sanitize -> Safety Guard -> Input Guard -> Semantic Cache ->
    Hybrid Metadata Retrieval -> Symbolic Eligibility -> NLI Claim Verification ->
    Temperature-Calibrated Confidence Gate / HITL Escalation.
    """

    def __init__(self, knowledge_base: List[Dict], config: Optional[SahayakConfig] = None):
        self.cfg = config or SahayakConfig()
        self.input_guard = InputGuard(
            long_thresh=self.cfg.gibberish_bigram_threshold_long,
            med_thresh=self.cfg.gibberish_bigram_threshold_med
        )
        self.safety_guard = SafetyGuard(fuzzy_threshold=self.cfg.emergency_fuzzy_threshold)
        self.retriever = HybridRetriever(
            documents=knowledge_base,
            dense_weight=self.cfg.dense_weight,
            sparse_weight=self.cfg.sparse_weight
        )
        self.eligibility_engine = SymbolicEligibilityEngine()
        self.nli_verifier = ClaimNLIVerifier()
        self.cache: Dict[str, Dict] = {}

    def _calibrate_confidence(self, raw_conf: float) -> float:
        eps = 1e-6
        p = min(max(raw_conf, eps), 1.0 - eps)
        logit = math.log(p / (1.0 - p))
        scaled = 1.0 / (1.0 + math.exp(-logit / self.cfg.calibration_temperature))
        return round(scaled, 4)

    def query(self, user_text: str, user_profile: Optional[Dict] = None, state: Optional[str] = None) -> Dict:
        user_profile = user_profile or {}

        # Stage 1: Safety / Emergency Priority Interception
        safety = self.safety_guard.check(user_text)
        if safety["is_emergency"]:
            return {
                "status": "EMERGENCY_ESCALATION",
                "category": safety["category"],
                "answer": safety["response"],
                "confidence": 0.995
            }

        # Stage 2: Input Guard (Gibberish & Injection Rejection)
        guard = self.input_guard.validate(user_text)
        if not guard["valid"]:
            return {
                "status": "REJECTED_INPUT",
                "reason": guard["reason"],
                "answer": "Please enter a clear question about a government scheme or eligibility criteria.",
                "confidence": 0.99
            }

        clean_q = guard["clean_query"]
        cache_key = f"{clean_q.lower()}|{state}|{sorted(user_profile.items())}"
        if cache_key in self.cache:
            cached = dict(self.cache[cache_key])
            cached["cache_hit"] = True
            return cached

        # Stage 3: Hybrid Metadata-Filtered Retrieval + Reranking
        hits = self.retriever.search(clean_q, state_filter=state, top_k=self.cfg.top_k_rerank)
        if not hits or hits[0]["rerank_score"] < self.cfg.rerank_confidence_threshold:
            return {
                "status": "CLARIFY_OR_ESCALATE",
                "answer": "Could you specify the exact scheme name or your state so I can verify official rules accurately?",
                "confidence": hits[0]["rerank_score"] if hits else 0.0
            }

        top_doc = hits[0]

        # Stage 4: Neuro-Symbolic Eligibility Reasoning
        elig = self.eligibility_engine.evaluate(user_profile, top_doc.get("rules", {}))

        # Stage 5: Grounded Draft Generation + NLI Claim Verification
        draft_claims = [
            f"Scheme: {top_doc['title']}.",
            top_doc["text"]
        ] + elig["reasons"]

        evidence_pool = [f"{h['title']} {h['text']}" for h in hits] + elig["reasons"]
        nli = self.nli_verifier.verify_response(
            draft_claims=draft_claims,
            evidence_texts=evidence_pool,
            threshold=self.cfg.nli_entailment_threshold
        )

        raw_conf = 0.45 * top_doc["rerank_score"] + 0.35 * elig["confidence"] + 0.20 * nli["faithfulness_score"]
        calibrated_conf = self._calibrate_confidence(raw_conf)

        if not nli["passed"] or calibrated_conf < self.cfg.escalation_threshold:
            return {
                "status": "HITL_ESCALATION",
                "answer": "I found partial scheme details, but verification confidence is below threshold. Routing to a human advisor.",
                "confidence": calibrated_conf,
                "nli_report": nli
            }

        result = {
            "status": "VERIFIED_ANSWER",
            "scheme": top_doc["title"],
            "eligible": elig["eligible"],
            "answer": " ".join(nli["verified_claims"]),
            "confidence": calibrated_conf,
            "faithfulness": nli["faithfulness_score"],
            "cache_hit": False
        }
        self.cache[cache_key] = result
        return result

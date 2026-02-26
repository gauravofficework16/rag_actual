"""
Reranker - Relevance Scoring, Confidence & Fact Verification
Uses Ollama LLM to rerank retrieved results, compute confidence,
and cross-check answers against multiple sources.
"""

import os
import re
import sys
from typing import List, Dict, Any
from langchain_ollama import ChatOllama
from langchain_core.documents import Document

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OLLAMA_HOST, LLM_CHAT_MODEL, RERANKER_TOP_N

os.environ["OLLAMA_HOST"] = OLLAMA_HOST


class Reranker:
    """Reranks retrieved documents using Ollama LLM scoring."""

    def __init__(self, model: str = None, top_n: int = None):
        self.model = model or LLM_CHAT_MODEL
        self.top_n = top_n or RERANKER_TOP_N
        self.llm = ChatOllama(model=self.model, temperature=0)

    def rerank(self, query: str, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank documents by relevance to the query.
        Uses LLM to score each document's relevance.
        Returns top_n most relevant documents.
        """
        if not documents:
            return []

        scored_docs = []
        for doc in documents:
            content = doc["content"][:1500]  # Limit for scoring efficiency
            score = self._score_relevance(query, content)
            scored_docs.append({
                **doc,
                "rerank_score": score,
                "final_score": (doc.get("score", 0) * 0.4) + (score * 0.6),
            })

        # Sort by final combined score
        scored_docs.sort(key=lambda x: x["final_score"], reverse=True)

        # Take top N
        reranked = scored_docs[:self.top_n]

        print(f"[Reranker] ✓ Reranked {len(documents)} → {len(reranked)} documents")
        return reranked

    def _score_relevance(self, query: str, content: str) -> float:
        """Score how relevant a content passage is to the query using LLM."""
        prompt = (
            f"Rate the relevance of the following passage to the query on a scale of 0 to 10.\n"
            f"ONLY output a single number (0-10), nothing else.\n\n"
            f"Query: {query}\n\n"
            f"Passage: {content[:1000]}\n\n"
            f"Relevance score (0-10):"
        )
        try:
            response = self.llm.invoke(prompt)
            text = response.content.strip()
            match = re.search(r"(\d+\.?\d*)", text)
            if match:
                score = float(match.group(1))
                return min(score / 10.0, 1.0)  # Normalize to 0-1
            return 0.5
        except Exception as e:
            print(f"[Reranker] Scoring failed: {e}")
            return 0.5  # Default middle score

    # ------------------------------------------------------------------
    # Confidence Scoring
    # ------------------------------------------------------------------

    def compute_confidence(
        self,
        query: str,
        answer: str,
        reranked_docs: List[Dict[str, Any]],
        context: str,
    ) -> Dict[str, Any]:
        """
        Compute a confidence score for an answer.

        Uses three signals:
          1. Source coverage   – how many sources agree with the answer
          2. Retrieval quality – average final_score of used sources
          3. LLM self-check   – LLM rates its own certainty

        Returns dict with:
          score (0-1), level (high/medium/low), reasoning (str),
          source_agreement (int), avg_retrieval_score (float)
        """
        # --- Signal 1: Source agreement ---
        agreement_count = 0
        for doc in reranked_docs:
            snippet = doc.get("content", "")[:600]
            if self._snippet_supports_answer(query, answer, snippet):
                agreement_count += 1

        total = max(len(reranked_docs), 1)
        source_ratio = agreement_count / total  # 0-1

        # --- Signal 2: Retrieval quality ---
        scores = [d.get("final_score", 0) for d in reranked_docs]
        avg_retrieval = sum(scores) / max(len(scores), 1)

        # --- Signal 3: LLM self-check ---
        llm_certainty = self._llm_certainty(query, answer, context)

        # --- Weighted combination ---
        confidence = (source_ratio * 0.35) + (avg_retrieval * 0.25) + (llm_certainty * 0.40)
        confidence = round(min(max(confidence, 0.0), 1.0), 3)

        # --- Level ---
        if confidence >= 0.70:
            level = "high"
        elif confidence >= 0.40:
            level = "medium"
        else:
            level = "low"

        # --- Build short reasoning ---
        reasoning_parts = []
        reasoning_parts.append(
            f"{agreement_count}/{total} sources support the answer"
        )
        reasoning_parts.append(
            f"avg retrieval score {avg_retrieval:.2f}"
        )
        if llm_certainty >= 0.7:
            reasoning_parts.append("LLM is confident in the answer")
        elif llm_certainty >= 0.4:
            reasoning_parts.append("LLM is partially confident")
        else:
            reasoning_parts.append("LLM has low self-certainty")

        return {
            "score": confidence,
            "level": level,
            "reasoning": "; ".join(reasoning_parts),
            "source_agreement": agreement_count,
            "total_sources": total,
            "avg_retrieval_score": round(avg_retrieval, 3),
            "llm_certainty": round(llm_certainty, 3),
        }

    def _snippet_supports_answer(self, query: str, answer: str, snippet: str) -> bool:
        """Quick check: does this snippet support the answer?"""
        prompt = (
            "Does the following passage support the given answer to the query?\n"
            "Reply ONLY with YES or NO.\n\n"
            f"Query: {query}\n"
            f"Answer: {answer[:500]}\n"
            f"Passage: {snippet}\n\n"
            "Supported (YES/NO):"
        )
        try:
            resp = self.llm.invoke(prompt)
            return "YES" in resp.content.strip().upper()
        except Exception:
            return False

    def _llm_certainty(self, query: str, answer: str, context: str) -> float:
        """Ask LLM to rate its own certainty 0-10."""
        prompt = (
            "Rate how certain you are that the following answer is correct "
            "and fully supported by the context. "
            "Reply ONLY with a single number 0-10.\n\n"
            f"Query: {query}\n"
            f"Context: {context[:1500]}\n"
            f"Answer: {answer[:500]}\n\n"
            "Certainty (0-10):"
        )
        try:
            resp = self.llm.invoke(prompt)
            match = re.search(r"(\d+\.?\d*)", resp.content.strip())
            if match:
                return min(float(match.group(1)) / 10.0, 1.0)
            return 0.5
        except Exception:
            return 0.5

    # ------------------------------------------------------------------
    # Fact Verification (cross-check against sources)
    # ------------------------------------------------------------------

    def verify_facts(
        self,
        query: str,
        answer: str,
        reranked_docs: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Cross-check each claim in the answer against retrieved sources.

        Returns:
          status: "verified" | "partially_verified" | "unverified"
          claims: List[{claim, supported, evidence}]
          verified_ratio: float 0-1
        """
        # Step 1: Extract claims from the answer
        claims = self._extract_claims(answer)
        if not claims:
            return {
                "status": "verified",
                "claims": [],
                "verified_ratio": 1.0,
                "summary": "No verifiable claims found in answer.",
            }

        # Step 2: Check each claim against ALL sources
        checked_claims = []
        for claim in claims:
            supported = False
            evidence = ""
            for doc in reranked_docs:
                snippet = doc.get("content", "")[:800]
                if self._claim_in_source(claim, snippet):
                    supported = True
                    evidence = snippet[:200]
                    break
            checked_claims.append({
                "claim": claim,
                "supported": supported,
                "evidence": evidence if supported else "No supporting source found",
            })

        # Step 3: Compute ratio
        num_supported = sum(1 for c in checked_claims if c["supported"])
        total_claims = len(checked_claims)
        ratio = num_supported / max(total_claims, 1)

        if ratio >= 0.8:
            status = "verified"
        elif ratio >= 0.4:
            status = "partially_verified"
        else:
            status = "unverified"

        return {
            "status": status,
            "claims": checked_claims,
            "verified_ratio": round(ratio, 2),
            "summary": f"{num_supported}/{total_claims} claims verified against sources.",
        }

    def _extract_claims(self, answer: str) -> List[str]:
        """Extract key factual claims from the answer."""
        prompt = (
            "Extract the key factual claims from the following text. "
            "List each claim on a separate line, numbered. "
            "Keep each claim short (1 sentence). Max 5 claims.\n\n"
            f"Text: {answer[:1500]}\n\n"
            "Claims:"
        )
        try:
            resp = self.llm.invoke(prompt)
            lines = resp.content.strip().split("\n")
            claims = []
            for line in lines:
                cleaned = re.sub(r"^\d+[\.\)]\s*", "", line.strip())
                if cleaned and len(cleaned) > 10:
                    claims.append(cleaned)
            return claims[:5]
        except Exception:
            return []

    def _claim_in_source(self, claim: str, source: str) -> bool:
        """Check if a specific claim is supported by a source snippet."""
        prompt = (
            "Does the following source passage support this claim?\n"
            "Reply ONLY with YES or NO.\n\n"
            f"Claim: {claim}\n"
            f"Source: {source}\n\n"
            "Supported (YES/NO):"
        )
        try:
            resp = self.llm.invoke(prompt)
            return "YES" in resp.content.strip().upper()
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Original helpers
    # ------------------------------------------------------------------

    def rerank_documents(self, query: str, documents: List[Document]) -> List[Document]:
        """Rerank LangChain Document objects."""
        doc_dicts = [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": doc.metadata.get("retrieval_score", 0.5),
            }
            for doc in documents
        ]

        reranked = self.rerank(query, doc_dicts)

        return [
            Document(
                page_content=d["content"],
                metadata={
                    **d["metadata"],
                    "rerank_score": d["rerank_score"],
                    "final_score": d["final_score"],
                },
            )
            for d in reranked
        ]

    def validate_answer(self, query: str, answer: str, context: str) -> Dict[str, Any]:
        """
        Validate that the generated answer is grounded in the context.
        Returns validation result with confidence.
        """
        prompt = (
            f"You are a validation system. Check if the answer is supported by the context.\n"
            f"Reply ONLY with: VALID, PARTIAL, or INVALID followed by a brief reason.\n\n"
            f"Query: {query}\n"
            f"Context: {context[:2000]}\n"
            f"Answer: {answer}\n\n"
            f"Validation:"
        )
        try:
            response = self.llm.invoke(prompt)
            text = response.content.strip()
            if "VALID" in text.upper() and "INVALID" not in text.upper():
                return {"status": "valid", "confidence": 0.9, "detail": text}
            elif "PARTIAL" in text.upper():
                return {"status": "partial", "confidence": 0.6, "detail": text}
            else:
                return {"status": "invalid", "confidence": 0.3, "detail": text}
        except Exception as e:
            return {"status": "unknown", "confidence": 0.5, "detail": str(e)}

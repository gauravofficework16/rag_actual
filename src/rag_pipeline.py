"""
Graph RAG Pipeline
Full pipeline: Ingest → Index → Hybrid Retrieve → Rerank → Generate
Includes: Confidence scoring, fact verification, streaming, query history.
"""

import os
import sys
import time
from typing import Optional, Dict, Any, Generator
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    OLLAMA_HOST, LLM_CHAT_MODEL,
    FAISS_INDEX_DIR, PDF_PATH, RETRIEVER_TOP_K, RERANKER_TOP_N,
)
from pdf_processor import process_pdf, build_combined_documents
from semantic_chunker import semantic_chunk_documents
from vector_store import VectorStore
from graph_builder import GraphBuilder
from hybrid_retriever import HybridRetriever
from reranker import Reranker
from query_history import QueryHistory

os.environ["OLLAMA_HOST"] = OLLAMA_HOST


SYSTEM_PROMPT = (
    "You are an expert assistant for the Explosive Rules 2008 document. "
    "Use ONLY the provided context to answer questions accurately. "
    "When the context contains table data, present it in a structured format. "
    "If the answer involves specific rules, mention the rule numbers. "
    "If the answer is not found in the context, say: "
    "'I could not find information about this in the Explosive Rules document.'\n\n"
    "Context:\n{context}"
)


class GraphRAGPipeline:
    """Complete Graph RAG pipeline with hybrid retrieval, reranking,
    confidence scoring, fact verification, streaming, and query history."""

    def __init__(self):
        self.vector_store: Optional[VectorStore] = None
        self.graph_builder: Optional[GraphBuilder] = None
        self.hybrid_retriever: Optional[HybridRetriever] = None
        self.reranker: Optional[Reranker] = None
        self.llm = None
        self.history = QueryHistory()
        self._is_ready = False

    def ingest(self, pdf_path: str = None):
        """
        Full ingestion pipeline:
        1. Parse PDF (with tables)
        2. Semantic chunking
        3. Build FAISS index
        4. Build Neo4j graph
        """
        pdf_path = pdf_path or PDF_PATH

        # Step 1: Parse PDF
        print("\n" + "="*60)
        print("STEP 1: Parsing PDF")
        print("="*60)
        parsed = process_pdf(pdf_path)
        combined = build_combined_documents(parsed)

        # Step 2: Semantic Chunking
        print("\n" + "="*60)
        print("STEP 2: Semantic Chunking")
        print("="*60)
        chunks = semantic_chunk_documents(combined)

        # Step 3: FAISS Vector Store
        print("\n" + "="*60)
        print("STEP 3: Building FAISS Vector Store")
        print("="*60)
        self.vector_store = VectorStore()
        self.vector_store.create_index(chunks)

        # Step 4: Neo4j Graph
        print("\n" + "="*60)
        print("STEP 4: Building Neo4j Knowledge Graph")
        print("="*60)
        self.graph_builder = GraphBuilder()
        self.graph_builder.connect()
        self.graph_builder.clear_graph()
        self.graph_builder.create_indexes()
        self.graph_builder.build_graph(chunks, source=pdf_path)

        stats = self.graph_builder.get_stats()
        print(f"\nGraph Stats: {stats}")

        print("\n" + "="*60)
        print("✓ INGESTION COMPLETE")
        print("="*60)

        return chunks

    def load(self):
        """Load existing indices (FAISS + Neo4j) for querying."""
        # Load FAISS
        self.vector_store = VectorStore()
        if not self.vector_store.index_exists():
            raise FileNotFoundError(
                f"FAISS index not found at {FAISS_INDEX_DIR}. Run ingestion first."
            )
        self.vector_store.load_index()

        # Connect to Neo4j
        self.graph_builder = GraphBuilder()
        self.graph_builder.connect()

        # Setup hybrid retriever
        self.hybrid_retriever = HybridRetriever(self.vector_store, self.graph_builder)

        # Setup reranker
        self.reranker = Reranker()

        # Setup LLM (non-streaming for normal calls)
        self.llm = ChatOllama(model=LLM_CHAT_MODEL, temperature=0)

        self._is_ready = True
        print("[Pipeline] ✓ Graph RAG Pipeline loaded and ready")

    def query(
        self,
        question: str,
        validate: bool = False,
        compute_confidence: bool = True,
        verify_facts: bool = False,
    ) -> Dict[str, Any]:
        """
        Full query pipeline:
        1. Hybrid retrieval (FAISS + Neo4j)
        2. Rerank results
        3. Generate answer with LLM
        4. Compute confidence score
        5. Optionally verify facts
        6. Save to query history
        """
        if not self._is_ready:
            self.load()

        start_time = time.time()

        # Step 1: Hybrid Retrieval
        raw_results = self.hybrid_retriever.retrieve(question, top_k=RETRIEVER_TOP_K)

        # Step 2: Rerank
        reranked = self.reranker.rerank(question, raw_results)

        # Step 3: Build context
        context_parts = [r["content"] for r in reranked]
        context = "\n\n---\n\n".join(context_parts)

        # Step 4: Generate answer
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ])

        chain = prompt | self.llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": question})

        elapsed = time.time() - start_time

        # Build sources list
        sources = [
            {
                "content": r["content"][:300],
                "source": r.get("source", "unknown"),
                "score": round(r.get("final_score", 0), 3),
                "page": r.get("metadata", {}).get("page", "N/A"),
            }
            for r in reranked
        ]

        result = {
            "question": question,
            "answer": answer,
            "sources": sources,
            "num_sources": len(reranked),
            "response_time": round(elapsed, 2),
        }

        # Step 5: Confidence scoring
        if compute_confidence:
            try:
                confidence = self.reranker.compute_confidence(
                    question, answer, reranked, context
                )
                result["confidence"] = confidence
            except Exception as e:
                print(f"[Pipeline] Confidence scoring error: {e}")
                result["confidence"] = {
                    "score": 0.5, "level": "medium",
                    "reasoning": "Could not compute confidence",
                }

        # Step 6: Fact verification
        if verify_facts:
            try:
                verification = self.reranker.verify_facts(question, answer, reranked)
                result["verification"] = verification
            except Exception as e:
                print(f"[Pipeline] Fact verification error: {e}")
                result["verification"] = {
                    "status": "unknown",
                    "summary": f"Verification error: {e}",
                }

        # Step 7: Legacy validation (if requested)
        if validate:
            try:
                validation = self.reranker.validate_answer(question, answer, context)
                result["validation"] = validation
            except Exception as e:
                result["validation"] = {"status": "unknown", "detail": str(e)}

        # Step 8: Save to history
        try:
            self.history.save_query(
                question=question,
                answer=answer,
                confidence=result.get("confidence"),
                sources=sources,
                verification=result.get("verification"),
                response_time=elapsed,
            )
        except Exception as e:
            print(f"[Pipeline] History save error: {e}")

        return result

    def query_stream(self, question: str, verify_facts: bool = False) -> Generator[Dict[str, Any], None, None]:
        """
        Streaming query pipeline.
        Yields partial results as they become available:
          - {"type": "status", "message": "..."}
          - {"type": "token", "token": "..."}
          - {"type": "sources", "sources": [...], "reranked": [...]}
          - {"type": "confidence", "confidence": {...}}
          - {"type": "verification", "verification": {...}}
          - {"type": "done", "full_answer": "...", "response_time": float}
        """
        if not self._is_ready:
            self.load()

        start_time = time.time()

        # Step 1: Retrieve
        yield {"type": "status", "message": "Searching documents..."}
        raw_results = self.hybrid_retriever.retrieve(question, top_k=RETRIEVER_TOP_K)

        # Step 2: Rerank
        yield {"type": "status", "message": "Reranking results..."}
        reranked = self.reranker.rerank(question, raw_results)

        # Emit sources early
        sources = [
            {
                "content": r["content"][:300],
                "source": r.get("source", "unknown"),
                "score": round(r.get("final_score", 0), 3),
                "page": r.get("metadata", {}).get("page", "N/A"),
            }
            for r in reranked
        ]
        yield {"type": "sources", "sources": sources, "num_sources": len(sources), "reranked": reranked}

        # Step 3: Build context
        context_parts = [r["content"] for r in reranked]
        context = "\n\n---\n\n".join(context_parts)

        # Step 4: Stream answer tokens
        yield {"type": "status", "message": "Generating answer..."}

        streaming_llm = ChatOllama(
            model=LLM_CHAT_MODEL, temperature=0, streaming=True
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ])

        full_answer = ""
        try:
            for chunk in streaming_llm.stream(
                prompt.format_messages(context=context, question=question)
            ):
                token = chunk.content
                if token:
                    full_answer += token
                    yield {"type": "token", "token": token}
        except Exception as e:
            yield {"type": "error", "message": f"Streaming error: {e}"}
            return

        elapsed = time.time() - start_time

        # Step 5: Confidence (post-stream)
        yield {"type": "status", "message": "Computing confidence..."}
        try:
            confidence = self.reranker.compute_confidence(
                question, full_answer, reranked, context
            )
        except Exception:
            confidence = {"score": 0.5, "level": "medium", "reasoning": "Error computing"}
        yield {"type": "confidence", "confidence": confidence}

        # Step 6: Fact verification (if enabled)
        verification = {}
        if verify_facts and full_answer:
            yield {"type": "status", "message": "Verifying facts..."}
            try:
                verification = self.reranker.verify_facts(
                    question, full_answer, reranked
                )
            except Exception:
                verification = {"status": "unknown", "summary": "Verification error"}
            yield {"type": "verification", "verification": verification}

        # Step 7: Save to history (with verification data)
        try:
            self.history.save_query(
                question=question,
                answer=full_answer,
                confidence=confidence,
                sources=sources,
                verification=verification,
                response_time=elapsed,
            )
        except Exception:
            pass

        yield {
            "type": "done",
            "full_answer": full_answer,
            "response_time": round(elapsed, 2),
        }

    def query_simple(self, question: str) -> str:
        """Simple query that returns just the answer string."""
        result = self.query(question, compute_confidence=False)
        return result["answer"]

    def get_history(self, limit: int = 20):
        """Get recent query history."""
        return self.history.get_recent(limit)

    def get_analytics(self):
        """Get usage analytics."""
        return self.history.get_analytics()

    def close(self):
        """Clean up connections."""
        if self.graph_builder:
            self.graph_builder.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Graph RAG Pipeline")
    parser.add_argument("--ingest", action="store_true", help="Run full ingestion")
    parser.add_argument("--query", type=str, help="Ask a question")
    parser.add_argument("--verify", action="store_true", help="Enable fact verification")
    parser.add_argument("--history", action="store_true", help="Show query history")
    parser.add_argument("--analytics", action="store_true", help="Show analytics")
    args = parser.parse_args()

    pipeline = GraphRAGPipeline()

    try:
        if args.ingest:
            pipeline.ingest()

        elif args.query:
            pipeline.load()
            result = pipeline.query(
                args.query,
                validate=True,
                compute_confidence=True,
                verify_facts=args.verify,
            )
            print(f"\nQuestion: {result['question']}")
            print(f"\nAnswer: {result['answer']}")
            print(f"\nResponse Time: {result['response_time']}s")

            # Confidence
            if "confidence" in result:
                c = result["confidence"]
                print(f"\nConfidence: {c['level'].upper()} ({c['score']:.0%})")
                print(f"  Reasoning: {c['reasoning']}")

            # Sources
            print(f"\nSources ({result['num_sources']}):")
            for s in result["sources"]:
                print(f"  [{s['source']}] Page {s['page']} (score: {s['score']})")
                print(f"    {s['content'][:150]}...")

            # Fact verification
            if "verification" in result:
                v = result["verification"]
                print(f"\nFact Verification: {v['status'].upper()}")
                print(f"  {v['summary']}")
                for claim in v.get("claims", []):
                    icon = "✓" if claim["supported"] else "✗"
                    print(f"  {icon} {claim['claim']}")

            # Validation
            if "validation" in result:
                print(f"\nValidation: {result['validation']}")

        elif args.history:
            records = pipeline.history.get_recent(10)
            if not records:
                print("No query history yet.")
            else:
                print(f"\n{'='*60}")
                print(f"RECENT QUERIES ({len(records)})")
                print(f"{'='*60}")
                for r in records:
                    print(f"\n  [{r['timestamp'][:19]}] {r['question'][:80]}")
                    print(f"    Confidence: {r['confidence_level']} ({r['confidence_score']:.0%})"
                          f"  |  Time: {r['response_time_sec']}s")

        elif args.analytics:
            a = pipeline.history.get_analytics()
            print(f"\n{'='*60}")
            print(f"ANALYTICS")
            print(f"{'='*60}")
            print(f"  Total queries    : {a['total_queries']}")
            print(f"  Avg confidence   : {a['avg_confidence']:.0%}")
            print(f"  Avg response time: {a['avg_response_time']}s")
            print(f"  Confidence dist  : {a['confidence_distribution']}")
            print(f"  Source breakdown  : {a['source_breakdown']}")
            if a["verification_stats"]:
                print(f"  Verification     : {a['verification_stats']}")

        else:
            print("Usage:")
            print("  python src/rag_pipeline.py --ingest              # Ingest PDF")
            print("  python src/rag_pipeline.py --query 'text'        # Ask a question")
            print("  python src/rag_pipeline.py --query 'text' --verify  # With fact check")
            print("  python src/rag_pipeline.py --history             # Show history")
            print("  python src/rag_pipeline.py --analytics           # Show analytics")
    finally:
        pipeline.close()

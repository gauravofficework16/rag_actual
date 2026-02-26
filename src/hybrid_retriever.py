"""
Hybrid Retriever
Combines FAISS vector search + Neo4j graph search.
Merges, deduplicates, and returns unified results.
"""

import os
import sys
from typing import List, Dict, Any
from langchain_core.documents import Document

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RETRIEVER_TOP_K


class HybridRetriever:
    """Combines FAISS vector search and Neo4j graph search."""

    def __init__(self, vector_store, graph_builder):
        """
        Args:
            vector_store: VectorStore instance (FAISS)
            graph_builder: GraphBuilder instance (Neo4j)
        """
        self.vector_store = vector_store
        self.graph_builder = graph_builder

    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        """
        Hybrid retrieval: FAISS + Neo4j combined.
        Returns deduplicated, scored results.
        """
        top_k = top_k or RETRIEVER_TOP_K
        results = []
        seen_content = set()

        # 1. FAISS Vector Search
        faiss_results = self._faiss_search(query, k=top_k)
        for item in faiss_results:
            content_key = item["content"][:200]  # Dedup key
            if content_key not in seen_content:
                seen_content.add(content_key)
                results.append(item)

        # 2. Neo4j Graph Search
        graph_results = self._graph_search(query, limit=top_k)
        for item in graph_results:
            content_key = item["content"][:200]
            if content_key not in seen_content:
                seen_content.add(content_key)
                results.append(item)

        # Sort by score (higher = better)
        results.sort(key=lambda x: x.get("score", 0), reverse=True)

        print(f"[Hybrid Retriever] ✓ Retrieved {len(results)} unique results "
              f"(FAISS: {len(faiss_results)}, Graph: {len(graph_results)})")

        return results

    def _faiss_search(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        """Run FAISS similarity search."""
        try:
            results_with_scores = self.vector_store.similarity_search_with_scores(query, k=k)
            items = []
            for doc, distance in results_with_scores:
                # Convert distance to similarity score (lower distance = higher score)
                score = 1.0 / (1.0 + distance)
                items.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": score,
                    "source": "faiss",
                })
            return items
        except Exception as e:
            print(f"[Hybrid Retriever] FAISS search error: {e}")
            return []

    def _graph_search(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Run Neo4j graph-based search."""
        try:
            # Get graph context (fulltext + neighbor expansion + tables)
            contents = self.graph_builder.get_graph_context(query, limit=limit)
            items = []
            for i, content in enumerate(contents):
                # Graph results get a base score, decreasing by position
                score = 0.8 - (i * 0.05)
                items.append({
                    "content": content,
                    "metadata": {"source_type": "graph"},
                    "score": max(score, 0.1),
                    "source": "neo4j",
                })
            return items
        except Exception as e:
            print(f"[Hybrid Retriever] Graph search error: {e}")
            return []

    def retrieve_as_documents(self, query: str, top_k: int = None) -> List[Document]:
        """Retrieve and return as LangChain Document objects."""
        results = self.retrieve(query, top_k)
        documents = []
        for r in results:
            meta = r.get("metadata", {})
            meta["retrieval_score"] = r.get("score", 0)
            meta["retrieval_source"] = r.get("source", "unknown")
            documents.append(Document(
                page_content=r["content"],
                metadata=meta,
            ))
        return documents

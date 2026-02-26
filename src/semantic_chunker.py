"""
Semantic Chunker - Intelligent Document Splitting
Uses Ollama embeddings to chunk by semantic similarity,
with section/clause-level awareness.
"""

import os
import sys
import re
from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OLLAMA_HOST, EMBD_MODEL, SEMANTIC_CHUNK_THRESHOLD

os.environ["OLLAMA_HOST"] = OLLAMA_HOST


def _split_by_sections(text: str) -> List[str]:
    """Pre-split text by major section boundaries (Rules, Chapters, Parts)."""
    # Patterns indicating section starts
    section_patterns = [
        r"\n(?=CHAPTER\s+[IVXLC]+)",
        r"\n(?=PART\s+[IVXLC]+)",
        r"\n(?=SCHEDULE\s+[IVXLC\d]+)",
        r"\n(?=Rule\s+\d+\.)",
        r"\n(?=\d{1,3}\.\s+[A-Z])",
    ]
    combined = "|".join(section_patterns)
    parts = re.split(combined, text)
    # Filter out tiny fragments
    return [p.strip() for p in parts if len(p.strip()) > 50]


def semantic_chunk_documents(
    combined_docs: List[Dict[str, Any]],
    embedding_model: str = None,
    threshold: float = None,
) -> List[Document]:
    """
    Perform semantic chunking on combined document blocks.
    Steps:
    1. Pre-split by section boundaries
    2. Apply semantic chunking within each section
    3. Preserve metadata (page, table info)
    """
    embedding_model = embedding_model or EMBD_MODEL
    threshold = threshold or SEMANTIC_CHUNK_THRESHOLD

    embeddings = OllamaEmbeddings(model=embedding_model)

    semantic_splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="standard_deviation",
        breakpoint_threshold_amount=threshold,
    )

    all_chunks: List[Document] = []
    chunk_id = 0

    for doc in combined_docs:
        content = doc["content"]
        metadata = doc.get("metadata", {})

        # If it's a standalone table doc, keep it as one chunk
        if metadata.get("type") == "table":
            chunk_id += 1
            all_chunks.append(Document(
                page_content=content,
                metadata={
                    **metadata,
                    "chunk_id": chunk_id,
                    "chunk_type": "table",
                },
            ))
            continue

        # Pre-split by section for better boundaries
        section_blocks = _split_by_sections(content)
        if not section_blocks:
            section_blocks = [content]

        for block in section_blocks:
            if len(block) < 100:
                # Too small for semantic chunking, keep as-is
                chunk_id += 1
                all_chunks.append(Document(
                    page_content=block,
                    metadata={
                        **metadata,
                        "chunk_id": chunk_id,
                        "chunk_type": "text_small",
                    },
                ))
                continue

            try:
                sub_chunks = semantic_splitter.create_documents([block])
                for sc in sub_chunks:
                    chunk_id += 1
                    sc.metadata = {
                        **metadata,
                        "chunk_id": chunk_id,
                        "chunk_type": "semantic",
                    }
                    all_chunks.append(sc)
            except Exception as e:
                # Fallback: keep block as single chunk
                chunk_id += 1
                all_chunks.append(Document(
                    page_content=block,
                    metadata={
                        **metadata,
                        "chunk_id": chunk_id,
                        "chunk_type": "fallback",
                    },
                ))
                print(f"  [Chunker] Warning: Fallback for block ({len(block)} chars): {e}")

    print(f"[Semantic Chunker] ✓ Created {len(all_chunks)} semantic chunks")
    return all_chunks


if __name__ == "__main__":
    from pdf_processor import process_pdf, build_combined_documents

    parsed = process_pdf()
    combined = build_combined_documents(parsed)
    chunks = semantic_chunk_documents(combined)

    print(f"\nTotal chunks: {len(chunks)}")
    for i, c in enumerate(chunks[:5]):
        print(f"\n--- Chunk {i+1} (type: {c.metadata.get('chunk_type')}, "
              f"page: {c.metadata.get('page')}) ---")
        print(c.page_content[:300])

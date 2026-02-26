"""
Neo4j Graph Builder
Builds a knowledge graph from semantic chunks.
Nodes: Document, Section, Chunk, Table
Relationships: CONTAINS, NEXT_CHUNK, HAS_TABLE, REFERENCES
"""

import os
import sys
import re
from typing import List, Optional
from langchain_core.documents import Document
from neo4j import GraphDatabase

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, PDF_PATH


class GraphBuilder:
    """Builds and manages Neo4j knowledge graph for the document."""

    def __init__(self, uri=None, username=None, password=None):
        self.uri = uri or NEO4J_URI
        self.username = username or NEO4J_USERNAME
        self.password = password or NEO4J_PASSWORD
        self.driver = None

    def connect(self):
        """Establish connection to Neo4j."""
        self.driver = GraphDatabase.driver(
            self.uri,
            auth=(self.username, self.password),
        )
        # Verify connectivity
        self.driver.verify_connectivity()
        print(f"[Graph Builder] ✓ Connected to Neo4j at {self.uri}")

    def close(self):
        """Close the Neo4j connection."""
        if self.driver:
            self.driver.close()

    def clear_graph(self):
        """Remove all nodes and relationships."""
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        print("[Graph Builder] ✓ Graph cleared")

    def create_indexes(self):
        """Create indexes for efficient querying."""
        queries = [
            "CREATE INDEX chunk_id IF NOT EXISTS FOR (c:Chunk) ON (c.chunk_id)",
            "CREATE INDEX chunk_type IF NOT EXISTS FOR (c:Chunk) ON (c.chunk_type)",
            "CREATE INDEX section_name IF NOT EXISTS FOR (s:Section) ON (s.name)",
            "CREATE INDEX table_page IF NOT EXISTS FOR (t:Table) ON (t.page)",
            "CREATE FULLTEXT INDEX chunk_content IF NOT EXISTS FOR (c:Chunk) ON EACH [c.content]",
        ]
        with self.driver.session() as session:
            for q in queries:
                try:
                    session.run(q)
                except Exception:
                    pass  # Index may already exist
        print("[Graph Builder] ✓ Indexes created")

    def build_graph(self, chunks: List[Document], source: str = None):
        """
        Build the knowledge graph from semantic chunks.
        Creates: Document -> Section -> Chunk nodes with relationships.
        """
        source = source or PDF_PATH

        with self.driver.session() as session:
            # 1. Create Document node
            session.run(
                "MERGE (d:Document {source: $source}) "
                "SET d.total_chunks = $total",
                source=source,
                total=len(chunks),
            )

            # 2. Track sections for grouping
            current_section = "General"
            sections_seen = set()

            prev_chunk_id = None

            for chunk in chunks:
                meta = chunk.metadata
                chunk_id = meta.get("chunk_id", 0)
                chunk_type = meta.get("chunk_type", "text")
                page = meta.get("page", 0)
                content = chunk.page_content

                # Detect section from content
                section_match = re.search(
                    r"(CHAPTER\s+[IVXLC]+|PART\s+[IVXLC]+|Rule\s+\d+|SCHEDULE\s+[IVXLC\d]+)",
                    content,
                    re.IGNORECASE,
                )
                if section_match:
                    current_section = section_match.group(1).strip()

                # Create Section node if new
                if current_section not in sections_seen:
                    session.run(
                        "MERGE (s:Section {name: $name}) "
                        "WITH s "
                        "MATCH (d:Document {source: $source}) "
                        "MERGE (d)-[:HAS_SECTION]->(s)",
                        name=current_section,
                        source=source,
                    )
                    sections_seen.add(current_section)

                # 3. Create Chunk node
                session.run(
                    "CREATE (c:Chunk {"
                    "  chunk_id: $chunk_id,"
                    "  content: $content,"
                    "  chunk_type: $chunk_type,"
                    "  page: $page,"
                    "  section: $section"
                    "}) "
                    "WITH c "
                    "MATCH (s:Section {name: $section}) "
                    "MERGE (s)-[:CONTAINS]->(c)",
                    chunk_id=chunk_id,
                    content=content[:5000],  # Limit for Neo4j
                    chunk_type=chunk_type,
                    page=page,
                    section=current_section,
                )

                # 4. Create NEXT_CHUNK relationship for sequential context
                if prev_chunk_id is not None:
                    session.run(
                        "MATCH (c1:Chunk {chunk_id: $prev_id}) "
                        "MATCH (c2:Chunk {chunk_id: $curr_id}) "
                        "MERGE (c1)-[:NEXT_CHUNK]->(c2)",
                        prev_id=prev_chunk_id,
                        curr_id=chunk_id,
                    )

                # 5. If it's a table chunk, create Table node
                if chunk_type == "table":
                    headers = meta.get("headers", "")
                    session.run(
                        "MATCH (c:Chunk {chunk_id: $chunk_id}) "
                        "CREATE (t:Table {"
                        "  page: $page,"
                        "  headers: $headers,"
                        "  num_rows: $num_rows"
                        "}) "
                        "MERGE (c)-[:HAS_TABLE]->(t)",
                        chunk_id=chunk_id,
                        page=page,
                        headers=headers,
                        num_rows=meta.get("num_rows", 0),
                    )

                prev_chunk_id = chunk_id

            # 6. Create cross-references between chunks that mention similar rules
            self._build_cross_references(session)

        print(f"[Graph Builder] ✓ Graph built with {len(chunks)} chunks, "
              f"{len(sections_seen)} sections")

    def _build_cross_references(self, session):
        """Create REFERENCES relationships between chunks mentioning same rules."""
        # Link chunks that reference the same Rule number
        session.run(
            "MATCH (c1:Chunk), (c2:Chunk) "
            "WHERE c1.chunk_id < c2.chunk_id "
            "AND c1.content =~ '.*Rule\\\\s+\\\\d+.*' "
            "AND c2.content =~ '.*Rule\\\\s+\\\\d+.*' "
            "AND c1.section = c2.section "
            "AND c1.chunk_id <> c2.chunk_id "
            "MERGE (c1)-[:SAME_SECTION]->(c2)"
        )

    def query_by_section(self, section_name: str, limit: int = 10) -> List[str]:
        """Retrieve chunks from a specific section."""
        with self.driver.session() as session:
            result = session.run(
                "MATCH (s:Section)-[:CONTAINS]->(c:Chunk) "
                "WHERE toLower(s.name) CONTAINS toLower($name) "
                "RETURN c.content AS content, c.chunk_id AS chunk_id, c.page AS page "
                "ORDER BY c.chunk_id "
                "LIMIT $limit",
                name=section_name,
                limit=limit,
            )
            return [record["content"] for record in result]

    def query_neighbors(self, chunk_id: int, depth: int = 1) -> List[str]:
        """Get neighboring chunks for context expansion."""
        with self.driver.session() as session:
            result = session.run(
                "MATCH (c:Chunk {chunk_id: $chunk_id})-[:NEXT_CHUNK*0..$depth]-(neighbor:Chunk) "
                "RETURN DISTINCT neighbor.content AS content, neighbor.chunk_id AS chunk_id "
                "ORDER BY neighbor.chunk_id",
                chunk_id=chunk_id,
                depth=depth,
            )
            return [record["content"] for record in result]

    def query_tables(self, keyword: str = "", limit: int = 5) -> List[str]:
        """Retrieve table chunks matching a keyword."""
        with self.driver.session() as session:
            if keyword:
                result = session.run(
                    "MATCH (c:Chunk {chunk_type: 'table'}) "
                    "WHERE toLower(c.content) CONTAINS toLower($keyword) "
                    "RETURN c.content AS content, c.page AS page "
                    "LIMIT $limit",
                    keyword=keyword,
                    limit=limit,
                )
            else:
                result = session.run(
                    "MATCH (c:Chunk {chunk_type: 'table'}) "
                    "RETURN c.content AS content, c.page AS page "
                    "LIMIT $limit",
                    limit=limit,
                )
            return [record["content"] for record in result]

    def fulltext_search(self, query: str, limit: int = 10) -> List[dict]:
        """Search chunks using Neo4j fulltext index."""
        with self.driver.session() as session:
            try:
                result = session.run(
                    "CALL db.index.fulltext.queryNodes('chunk_content', $query) "
                    "YIELD node, score "
                    "RETURN node.content AS content, node.chunk_id AS chunk_id, "
                    "       node.page AS page, node.section AS section, score "
                    "ORDER BY score DESC "
                    "LIMIT $limit",
                    query=query,
                    limit=limit,
                )
                return [dict(record) for record in result]
            except Exception:
                # Fallback if fulltext index not available
                return []

    def get_graph_context(self, query: str, limit: int = 10) -> List[str]:
        """
        Main graph retrieval: combines fulltext search + section traversal.
        Returns list of relevant content strings.
        """
        results = []
        seen_ids = set()

        # 1. Fulltext search
        ft_results = self.fulltext_search(query, limit=limit)
        for r in ft_results:
            if r["chunk_id"] not in seen_ids:
                results.append(r["content"])
                seen_ids.add(r["chunk_id"])

                # 2. Expand with neighbors
                neighbors = self.query_neighbors(r["chunk_id"], depth=1)
                for n in neighbors:
                    if len(results) < limit * 2:
                        results.append(n)

        # 3. Check for table-related queries
        table_keywords = ["table", "list", "schedule", "form", "quantity", "fee",
                          "limit", "distance", "capacity", "amount"]
        if any(kw in query.lower() for kw in table_keywords):
            table_results = self.query_tables(query, limit=3)
            results.extend(table_results)

        return results[:limit * 2]

    def get_stats(self) -> dict:
        """Get graph statistics."""
        with self.driver.session() as session:
            result = session.run(
                "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS count"
            )
            stats = {record["label"]: record["count"] for record in result}
            rel_result = session.run(
                "MATCH ()-[r]->() RETURN type(r) AS type, count(r) AS count"
            )
            stats["relationships"] = {
                record["type"]: record["count"] for record in rel_result
            }
            return stats


if __name__ == "__main__":
    from pdf_processor import process_pdf, build_combined_documents
    from semantic_chunker import semantic_chunk_documents

    # Process PDF
    parsed = process_pdf()
    combined = build_combined_documents(parsed)
    chunks = semantic_chunk_documents(combined)

    # Build graph
    gb = GraphBuilder()
    gb.connect()
    gb.clear_graph()
    gb.create_indexes()
    gb.build_graph(chunks)

    # Show stats
    stats = gb.get_stats()
    print(f"\n--- Graph Stats ---")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # Test query
    results = gb.get_graph_context("safety distance for storage", limit=5)
    print(f"\n--- Graph Query: 'safety distance for storage' ---")
    for r in results[:3]:
        print(f"  {r[:200]}...")

    gb.close()

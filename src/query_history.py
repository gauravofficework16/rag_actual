"""
Query History & Analytics
Stores all queries, answers, scores, and timings in a local SQLite database.
Provides analytics: most asked topics, avg confidence, usage patterns.
"""

import os
import sys
import json
import sqlite3
from datetime import datetime
from typing import List, Dict, Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "query_history.db",
)


class QueryHistory:
    """Manages query history with SQLite storage."""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or DB_PATH
        self._init_db()

    def _init_db(self):
        """Create tables if they don't exist."""
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS queries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT,
                    confidence_score REAL,
                    confidence_level TEXT,
                    num_sources INTEGER,
                    faiss_sources INTEGER DEFAULT 0,
                    neo4j_sources INTEGER DEFAULT 0,
                    response_time_sec REAL,
                    verification_status TEXT,
                    verified_ratio REAL,
                    sources_json TEXT,
                    metadata_json TEXT
                )
            """)
            conn.commit()

    def _conn(self) -> sqlite3.Connection:
        """Get a database connection."""
        return sqlite3.connect(self.db_path)

    def save_query(
        self,
        question: str,
        answer: str,
        confidence: Optional[Dict[str, Any]] = None,
        sources: Optional[List[Dict[str, Any]]] = None,
        verification: Optional[Dict[str, Any]] = None,
        response_time: float = 0.0,
    ) -> int:
        """
        Save a query result to history.
        Returns the row id.
        """
        confidence = confidence or {}
        sources = sources or []
        verification = verification or {}

        faiss_count = sum(1 for s in sources if s.get("source") == "faiss")
        neo4j_count = sum(1 for s in sources if s.get("source") == "neo4j")

        with self._conn() as conn:
            cursor = conn.execute(
                """
                INSERT INTO queries
                  (timestamp, question, answer, confidence_score, confidence_level,
                   num_sources, faiss_sources, neo4j_sources, response_time_sec,
                   verification_status, verified_ratio, sources_json, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().isoformat(),
                    question,
                    answer,
                    confidence.get("score", 0),
                    confidence.get("level", "unknown"),
                    len(sources),
                    faiss_count,
                    neo4j_count,
                    round(response_time, 2),
                    verification.get("status", ""),
                    verification.get("verified_ratio", 0),
                    json.dumps(sources, default=str),
                    json.dumps(
                        {"confidence": confidence, "verification": verification},
                        default=str,
                    ),
                ),
            )
            conn.commit()
            return cursor.lastrowid

    def get_recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Get recent queries, newest first."""
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM queries ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_all(self) -> List[Dict[str, Any]]:
        """Get all queries."""
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM queries ORDER BY id DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_analytics(self) -> Dict[str, Any]:
        """Compute usage analytics."""
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row

            total = conn.execute("SELECT COUNT(*) AS c FROM queries").fetchone()["c"]
            if total == 0:
                return {
                    "total_queries": 0,
                    "avg_confidence": 0,
                    "avg_response_time": 0,
                    "confidence_distribution": {"high": 0, "medium": 0, "low": 0},
                    "source_breakdown": {"faiss": 0, "neo4j": 0},
                    "verification_stats": {},
                }

            # Average confidence
            avg_conf = conn.execute(
                "SELECT AVG(confidence_score) AS a FROM queries"
            ).fetchone()["a"] or 0

            # Average response time
            avg_time = conn.execute(
                "SELECT AVG(response_time_sec) AS a FROM queries"
            ).fetchone()["a"] or 0

            # Confidence distribution
            conf_dist = {}
            for level in ("high", "medium", "low"):
                count = conn.execute(
                    "SELECT COUNT(*) AS c FROM queries WHERE confidence_level = ?",
                    (level,),
                ).fetchone()["c"]
                conf_dist[level] = count

            # Source breakdown
            faiss_total = conn.execute(
                "SELECT SUM(faiss_sources) AS s FROM queries"
            ).fetchone()["s"] or 0
            neo4j_total = conn.execute(
                "SELECT SUM(neo4j_sources) AS s FROM queries"
            ).fetchone()["s"] or 0

            # Verification stats
            ver_stats = {}
            for status in ("verified", "partially_verified", "unverified"):
                count = conn.execute(
                    "SELECT COUNT(*) AS c FROM queries WHERE verification_status = ?",
                    (status,),
                ).fetchone()["c"]
                if count > 0:
                    ver_stats[status] = count

            return {
                "total_queries": total,
                "avg_confidence": round(avg_conf, 3),
                "avg_response_time": round(avg_time, 2),
                "confidence_distribution": conf_dist,
                "source_breakdown": {"faiss": faiss_total, "neo4j": neo4j_total},
                "verification_stats": ver_stats,
            }

    def search_history(self, keyword: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Search queries by keyword in question or answer."""
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """SELECT * FROM queries
                   WHERE question LIKE ? OR answer LIKE ?
                   ORDER BY id DESC LIMIT ?""",
                (f"%{keyword}%", f"%{keyword}%", limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def clear_history(self):
        """Delete all query history."""
        with self._conn() as conn:
            conn.execute("DELETE FROM queries")
            conn.commit()

    def export_history(self, format: str = "json") -> str:
        """
        Export history as JSON string.
        Returns serialized data.
        """
        records = self.get_all()
        return json.dumps(records, indent=2, default=str)

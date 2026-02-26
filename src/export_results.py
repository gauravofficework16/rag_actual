"""
Export Results
Export query results as JSON, Markdown, or plain text with citations.
"""

import json
from datetime import datetime
from typing import Dict, Any, List, Optional


def export_as_json(result: Dict[str, Any]) -> str:
    """Export a single query result as formatted JSON."""
    export = {
        "exported_at": datetime.now().isoformat(),
        "question": result.get("question", ""),
        "answer": result.get("answer", ""),
        "confidence": result.get("confidence", {}),
        "verification": result.get("verification", {}),
        "response_time_sec": result.get("response_time", 0),
        "num_sources": result.get("num_sources", 0),
        "sources": result.get("sources", []),
    }
    return json.dumps(export, indent=2, default=str)


def export_as_markdown(result: Dict[str, Any]) -> str:
    """Export a single query result as Markdown with citations."""
    lines = []
    lines.append("# Query Result")
    lines.append(f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # Question
    lines.append("## Question")
    lines.append(result.get("question", "N/A"))
    lines.append("")

    # Answer
    lines.append("## Answer")
    lines.append(result.get("answer", "N/A"))
    lines.append("")

    # Confidence
    conf = result.get("confidence", {})
    if conf:
        level = conf.get("level", "unknown").upper()
        score = conf.get("score", 0)
        lines.append("## Confidence")
        lines.append(f"**{level}** ({score:.0%})")
        if conf.get("reasoning"):
            lines.append(f"- {conf['reasoning']}")
        lines.append("")

    # Fact Verification
    verif = result.get("verification", {})
    if verif and verif.get("status"):
        lines.append("## Fact Verification")
        lines.append(f"**Status**: {verif.get('status', 'N/A').upper()}")
        lines.append(f"**Summary**: {verif.get('summary', '')}")
        for claim in verif.get("claims", []):
            icon = "✓" if claim.get("supported") else "✗"
            lines.append(f"- {icon} {claim.get('claim', '')}")
        lines.append("")

    # Sources
    sources = result.get("sources", [])
    if sources:
        lines.append("## Sources")
        for i, src in enumerate(sources, 1):
            source_type = src.get("source", "unknown").upper()
            page = src.get("page", "N/A")
            score = src.get("score", 0)
            lines.append(f"### Source {i} [{source_type}]")
            lines.append(f"- **Page**: {page}")
            lines.append(f"- **Score**: {score:.3f}")
            lines.append(f"- **Content**: {src.get('content', '')[:300]}")
            lines.append("")

    # Response time
    rt = result.get("response_time", 0)
    if rt:
        lines.append(f"---")
        lines.append(f"*Response time: {rt:.1f}s*")

    return "\n".join(lines)


def export_as_text(result: Dict[str, Any]) -> str:
    """Export as plain text."""
    lines = []
    lines.append("=" * 60)
    lines.append("QUERY RESULT")
    lines.append("=" * 60)
    lines.append("")

    lines.append(f"Question: {result.get('question', '')}")
    lines.append("")
    lines.append(f"Answer:")
    lines.append(result.get("answer", ""))
    lines.append("")

    conf = result.get("confidence", {})
    if conf:
        lines.append(f"Confidence: {conf.get('level', '?').upper()} ({conf.get('score', 0):.0%})")
        lines.append(f"  {conf.get('reasoning', '')}")
        lines.append("")

    verif = result.get("verification", {})
    if verif and verif.get("status"):
        lines.append(f"Verification: {verif.get('status', '?').upper()}")
        lines.append(f"  {verif.get('summary', '')}")
        lines.append("")

    sources = result.get("sources", [])
    if sources:
        lines.append(f"Sources ({len(sources)}):")
        for i, src in enumerate(sources, 1):
            lines.append(
                f"  {i}. [{src.get('source', '?').upper()}] "
                f"Page {src.get('page', '?')} | "
                f"Score: {src.get('score', 0):.3f}"
            )
        lines.append("")

    rt = result.get("response_time", 0)
    if rt:
        lines.append(f"Response time: {rt:.1f}s")

    return "\n".join(lines)


def export_history_as_json(records: List[Dict[str, Any]]) -> str:
    """Export query history as JSON."""
    export = {
        "exported_at": datetime.now().isoformat(),
        "total_records": len(records),
        "queries": records,
    }
    return json.dumps(export, indent=2, default=str)


def export_history_as_markdown(records: List[Dict[str, Any]]) -> str:
    """Export query history as Markdown."""
    lines = []
    lines.append("# Query History Export")
    lines.append(f"**Exported**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**Total Queries**: {len(records)}")
    lines.append("")

    for i, r in enumerate(records, 1):
        ts = r.get("timestamp", "")[:19]
        lines.append(f"## {i}. [{ts}]")
        lines.append(f"**Q**: {r.get('question', '')}")
        lines.append(f"**A**: {r.get('answer', '')[:500]}")
        conf_level = r.get("confidence_level", "?")
        conf_score = r.get("confidence_score", 0)
        lines.append(
            f"**Confidence**: {conf_level.upper()} ({conf_score:.0%}) | "
            f"**Time**: {r.get('response_time_sec', 0)}s | "
            f"**Sources**: {r.get('num_sources', 0)}"
        )
        lines.append("")

    return "\n".join(lines)

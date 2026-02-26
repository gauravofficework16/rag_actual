"""
Graph RAG - Streamlit Web Application
Full-featured chat UI with streaming, confidence, verification, history, export.
"""

import streamlit as st
import os
import sys
import time
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import OLLAMA_HOST, PDF_PATH, FAISS_INDEX_DIR
from rag_pipeline import GraphRAGPipeline
from export_results import (
    export_as_json,
    export_as_markdown,
    export_as_text,
    export_history_as_json,
    export_history_as_markdown,
)

os.environ["OLLAMA_HOST"] = OLLAMA_HOST

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Explosive Rules - Graph RAG",
    page_icon="📜",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { max-width: 1200px; margin: 0 auto; }
    .source-box {
        background-color: #f0f2f6; border-left: 4px solid #4CAF50;
        padding: 10px; margin: 5px 0; border-radius: 4px; font-size: 0.85em;
    }
    .score-badge {
        display: inline-block; padding: 2px 8px; border-radius: 12px;
        font-size: 0.75em; font-weight: bold;
    }
    .neo4j-badge  { background-color: #018BFF; color: white; }
    .faiss-badge  { background-color: #FF6B35; color: white; }
    .conf-high    { color: #2E7D32; font-weight: bold; }
    .conf-medium  { color: #F57F17; font-weight: bold; }
    .conf-low     { color: #C62828; font-weight: bold; }
    .claim-ok     { color: #2E7D32; }
    .claim-fail   { color: #C62828; }
</style>
""", unsafe_allow_html=True)


# ── Pipeline (cached) ───────────────────────────────────────
@st.cache_resource
def load_pipeline():
    """Load the Graph RAG pipeline (cached across reruns)."""
    try:
        pipeline = GraphRAGPipeline()
        pipeline.load()
        return pipeline
    except FileNotFoundError:
        return None
    except Exception as e:
        st.error(f"Pipeline loading error: {e}")
        return None


# ── Helpers ──────────────────────────────────────────────────

def _confidence_html(conf: dict) -> str:
    """Render confidence badge as HTML."""
    level = conf.get("level", "unknown")
    score = conf.get("score", 0)
    css = {"high": "conf-high", "medium": "conf-medium", "low": "conf-low"}.get(level, "")
    icon = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(level, "⚪")
    return (
        f'{icon} <span class="{css}">{level.upper()}</span> '
        f'({score:.0%})'
    )


def _render_sources(sources: list):
    """Render source boxes."""
    for src in sources:
        stype = src.get("source", "unknown")
        badge = "neo4j-badge" if stype == "neo4j" else "faiss-badge"
        st.markdown(
            f'<div class="source-box">'
            f'<span class="score-badge {badge}">{stype.upper()}</span> '
            f'Page {src.get("page", "N/A")} · Score: {src.get("score", 0):.3f}'
            f'<br><small>{src.get("content", "")[:250]}...</small>'
            f'</div>',
            unsafe_allow_html=True,
        )


def _render_confidence(conf: dict):
    """Render confidence section."""
    st.markdown(f"**Confidence**: {_confidence_html(conf)}", unsafe_allow_html=True)
    reasoning = conf.get("reasoning", "")
    if reasoning:
        st.caption(f"Reasoning: {reasoning}")
    cols = st.columns(3)
    cols[0].metric("Sources Agree", f"{conf.get('source_agreement', 0)}/{conf.get('total_sources', 0)}")
    cols[1].metric("Retrieval Avg", f"{conf.get('avg_retrieval_score', 0):.2f}")
    cols[2].metric("LLM Certainty", f"{conf.get('llm_certainty', 0):.0%}")


def _render_verification(verif: dict):
    """Render fact verification section."""
    status = verif.get("status", "unknown")
    icon = {"verified": "✅", "partially_verified": "⚠️", "unverified": "❌"}.get(status, "❓")
    st.markdown(f"**Fact Check**: {icon} {status.upper()} — {verif.get('summary', '')}")
    claims = verif.get("claims", [])
    if claims:
        for c in claims:
            css = "claim-ok" if c["supported"] else "claim-fail"
            tick = "✓" if c["supported"] else "✗"
            st.markdown(
                f'<span class="{css}">{tick}</span> {c["claim"]}',
                unsafe_allow_html=True,
            )


# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📜 Graph RAG")
    st.markdown("**Explosive Rules 2008**")
    st.divider()

    # Status
    faiss_exists = os.path.exists(os.path.join(FAISS_INDEX_DIR, "index.faiss"))
    st.markdown("### System Status")
    if faiss_exists:
        st.success("✓ FAISS Index Ready")
    else:
        st.error("✗ FAISS Index Missing")
        st.caption("Run: `python src/rag_pipeline.py --ingest`")

    st.divider()

    # Settings
    st.markdown("### Settings")
    show_sources = st.toggle("Show Sources", value=True)
    enable_streaming = st.toggle("Streaming Mode", value=True)
    enable_confidence = st.toggle("Confidence Score", value=True)
    enable_verification = st.toggle("Fact Verification", value=False)

    st.divider()

    # Navigation
    st.markdown("### Navigation")
    page = st.radio(
        "Page",
        ["💬 Chat", "📊 History & Analytics"],
        label_visibility="collapsed",
    )

    st.divider()

    # Clear chat
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Powered by Ollama + Neo4j + FAISS")


# ── Load pipeline ────────────────────────────────────────────
pipeline = load_pipeline()

if pipeline is None:
    st.warning(
        "⚠️ Pipeline not ready. Please run ingestion first:\n\n"
        "```bash\npython src/rag_pipeline.py --ingest\n```"
    )
    st.stop()


# ══════════════════════════════════════════════════════════════
#  PAGE: CHAT
# ══════════════════════════════════════════════════════════════
if page == "💬 Chat":

    st.title("📜 Explosive Rules 2008")
    st.caption("Graph RAG Chatbot — Ask questions about the Explosive Rules document")

    # -- Session state --
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_result" not in st.session_state:
        st.session_state.last_result = None

    # -- Render history --
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                # Confidence badge inline
                if "confidence" in msg and enable_confidence:
                    st.markdown(
                        f"**Confidence**: {_confidence_html(msg['confidence'])}",
                        unsafe_allow_html=True,
                    )
                # Sources expander
                if "sources" in msg and show_sources and msg["sources"]:
                    with st.expander(f"📎 Sources ({msg.get('num_sources', 0)})"):
                        _render_sources(msg["sources"])
                        if "confidence" in msg and enable_confidence:
                            _render_confidence(msg["confidence"])
                        if "verification" in msg:
                            _render_verification(msg["verification"])

    # -- Chat input --
    if prompt := st.chat_input("Ask about the Explosive Rules..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # -- Generate response --
        with st.chat_message("assistant"):

            # ── STREAMING MODE ───────────────────────────────
            if enable_streaming:
                status_placeholder = st.empty()
                answer_placeholder = st.empty()
                sources_data = []
                confidence_data = {}
                full_answer = ""
                response_time = 0.0

                try:
                    for event in pipeline.query_stream(prompt, verify_facts=enable_verification):
                        etype = event["type"]

                        if etype == "status":
                            status_placeholder.caption(f"⏳ {event['message']}")

                        elif etype == "sources":
                            sources_data = event["sources"]

                        elif etype == "token":
                            full_answer += event["token"]
                            answer_placeholder.markdown(full_answer + "▌")

                        elif etype == "confidence":
                            confidence_data = event["confidence"]

                        elif etype == "verification":
                            verification_data = event["verification"]

                        elif etype == "done":
                            response_time = event["response_time"]

                        elif etype == "error":
                            st.error(event["message"])
                            break

                    # Final render
                    status_placeholder.empty()
                    answer_placeholder.markdown(full_answer)

                    # Confidence inline
                    if confidence_data and enable_confidence:
                        st.markdown(
                            f"**Confidence**: {_confidence_html(confidence_data)}",
                            unsafe_allow_html=True,
                        )

                    # Sources expander
                    if show_sources and sources_data:
                        with st.expander(f"📎 Sources ({len(sources_data)}) · {response_time:.1f}s"):
                            _render_sources(sources_data)
                            if confidence_data and enable_confidence:
                                _render_confidence(confidence_data)
                            if verification_data:
                                _render_verification(verification_data)

                    # Build result for export / history display
                    result = {
                        "question": prompt,
                        "answer": full_answer,
                        "sources": sources_data,
                        "num_sources": len(sources_data),
                        "confidence": confidence_data,
                        "verification": verification_data,
                        "response_time": response_time,
                    }
                    st.session_state.last_result = result

                    # Store in chat
                    msg_data = {
                        "role": "assistant",
                        "content": full_answer,
                        "sources": sources_data,
                        "num_sources": len(sources_data),
                        "confidence": confidence_data,
                        "verification": verification_data,
                    }
                    st.session_state.messages.append(msg_data)

                except Exception as e:
                    st.error(f"Error: {e}")
                    st.session_state.messages.append({
                        "role": "assistant", "content": f"Error: {e}",
                    })

            # ── NON-STREAMING MODE ───────────────────────────
            else:
                with st.spinner("Searching & analyzing..."):
                    start = time.time()
                    try:
                        result = pipeline.query(
                            prompt,
                            compute_confidence=enable_confidence,
                            verify_facts=enable_verification,
                        )
                        elapsed = time.time() - start
                        result["response_time"] = round(elapsed, 2)

                        answer = result["answer"]
                        st.markdown(answer)

                        # Confidence inline
                        conf = result.get("confidence", {})
                        if conf and enable_confidence:
                            st.markdown(
                                f"**Confidence**: {_confidence_html(conf)}",
                                unsafe_allow_html=True,
                            )

                        # Sources expander
                        if show_sources and result.get("sources"):
                            with st.expander(f"📎 Sources ({result['num_sources']}) · {elapsed:.1f}s"):
                                _render_sources(result["sources"])
                                if conf and enable_confidence:
                                    _render_confidence(conf)
                                verif = result.get("verification", {})
                                if verif:
                                    _render_verification(verif)

                        st.session_state.last_result = result

                        msg_data = {
                            "role": "assistant",
                            "content": answer,
                            "sources": result.get("sources", []),
                            "num_sources": result.get("num_sources", 0),
                            "confidence": result.get("confidence", {}),
                            "verification": result.get("verification", {}),
                        }
                        st.session_state.messages.append(msg_data)

                    except Exception as e:
                        st.error(f"Error: {e}")
                        st.session_state.messages.append({
                            "role": "assistant", "content": f"Error: {e}",
                        })

    # ── Export last result ────────────────────────────────────
    if st.session_state.get("last_result"):
        st.divider()
        st.markdown("### 📥 Export Last Result")
        exp_cols = st.columns(3)

        result_data = st.session_state.last_result

        with exp_cols[0]:
            json_str = export_as_json(result_data)
            st.download_button(
                "⬇ JSON",
                data=json_str,
                file_name="query_result.json",
                mime="application/json",
                use_container_width=True,
            )
        with exp_cols[1]:
            md_str = export_as_markdown(result_data)
            st.download_button(
                "⬇ Markdown",
                data=md_str,
                file_name="query_result.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with exp_cols[2]:
            txt_str = export_as_text(result_data)
            st.download_button(
                "⬇ Text",
                data=txt_str,
                file_name="query_result.txt",
                mime="text/plain",
                use_container_width=True,
            )


# ══════════════════════════════════════════════════════════════
#  PAGE: HISTORY & ANALYTICS
# ══════════════════════════════════════════════════════════════
elif page == "📊 History & Analytics":

    st.title("📊 Query History & Analytics")

    tab_history, tab_analytics = st.tabs(["History", "Analytics"])

    # ── History Tab ──────────────────────────────────────────
    with tab_history:
        records = pipeline.get_history(50)

        if not records:
            st.info("No queries recorded yet. Start chatting to build history!")
        else:
            st.markdown(f"**{len(records)}** queries recorded")

            # Search
            search_term = st.text_input("🔍 Search history", placeholder="Type keyword...")
            if search_term:
                records = pipeline.history.search_history(search_term, 50)
                st.caption(f"Found {len(records)} matching queries")

            # Display records
            for r in records:
                ts = r.get("timestamp", "")[:19]
                conf_level = r.get("confidence_level", "?")
                conf_score = r.get("confidence_score", 0)
                conf_icon = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(conf_level, "⚪")

                with st.expander(f"{conf_icon} {r.get('question', '?')[:80]}  —  {ts}"):
                    st.markdown(f"**Answer**: {r.get('answer', '')[:500]}")
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Confidence", f"{conf_level.upper()} ({conf_score:.0%})")
                    col2.metric("Sources", r.get("num_sources", 0))
                    col3.metric("Time", f"{r.get('response_time_sec', 0)}s")
                    ver = r.get("verification_status", "")
                    col4.metric("Verification", ver.upper() if ver else "N/A")

            # Export history
            st.divider()
            st.markdown("### Export History")
            hcols = st.columns(2)
            with hcols[0]:
                st.download_button(
                    "⬇ History (JSON)",
                    data=export_history_as_json(records),
                    file_name="query_history.json",
                    mime="application/json",
                    use_container_width=True,
                )
            with hcols[1]:
                st.download_button(
                    "⬇ History (Markdown)",
                    data=export_history_as_markdown(records),
                    file_name="query_history.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

            # Clear history
            st.divider()
            if st.button("🗑️ Clear All History", type="secondary"):
                pipeline.history.clear_history()
                st.success("History cleared!")
                st.rerun()

    # ── Analytics Tab ────────────────────────────────────────
    with tab_analytics:
        analytics = pipeline.get_analytics()

        if analytics["total_queries"] == 0:
            st.info("No data yet. Start querying to see analytics!")
        else:
            # Key metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Queries", analytics["total_queries"])
            m2.metric("Avg Confidence", f"{analytics['avg_confidence']:.0%}")
            m3.metric("Avg Response", f"{analytics['avg_response_time']:.1f}s")
            total_sources = (
                analytics["source_breakdown"]["faiss"]
                + analytics["source_breakdown"]["neo4j"]
            )
            m4.metric("Total Sources Used", total_sources)

            st.divider()

            # Confidence distribution
            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown("### Confidence Distribution")
                dist = analytics["confidence_distribution"]
                for level in ("high", "medium", "low"):
                    count = dist.get(level, 0)
                    icon = {"high": "🟢", "medium": "🟡", "low": "🔴"}[level]
                    total = max(analytics["total_queries"], 1)
                    pct = count / total * 100
                    st.markdown(f"{icon} **{level.upper()}**: {count} ({pct:.0f}%)")
                    st.progress(pct / 100)

            with col_b:
                st.markdown("### Source Breakdown")
                sb = analytics["source_breakdown"]
                faiss_n = sb.get("faiss", 0)
                neo4j_n = sb.get("neo4j", 0)
                total_s = max(faiss_n + neo4j_n, 1)
                st.markdown(f"🔶 **FAISS**: {faiss_n} ({faiss_n/total_s*100:.0f}%)")
                st.progress(faiss_n / total_s)
                st.markdown(f"🔵 **Neo4j**: {neo4j_n} ({neo4j_n/total_s*100:.0f}%)")
                st.progress(neo4j_n / total_s)

                # Verification stats
                vs = analytics.get("verification_stats", {})
                if vs:
                    st.markdown("### Verification Stats")
                    for status, count in vs.items():
                        icon = {
                            "verified": "✅",
                            "partially_verified": "⚠️",
                            "unverified": "❌",
                        }.get(status, "❓")
                        st.markdown(f"{icon} **{status}**: {count}")

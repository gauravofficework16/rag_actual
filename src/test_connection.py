"""
Test Connections - Ollama & Neo4j
Verify all external services are accessible.
"""

import requests
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    OLLAMA_IP, PORT, LLM_CHAT_MODEL, EMBD_MODEL,
    NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD,
)


def test_ollama():
    """Test Ollama LLM and embedding model connectivity."""
    url = f"http://{OLLAMA_IP}:{PORT}"
    print(f"\n{'='*50}")
    print(f"OLLAMA  —  {url}")
    print(f"{'='*50}")

    # Test chat model
    chat_url = f"{url}/api/chat"
    payload = {
        "model": LLM_CHAT_MODEL,
        "messages": [{"role": "user", "content": "Say 'OK'"}],
        "stream": False,
    }
    try:
        resp = requests.post(chat_url, json=payload, timeout=15)
        if resp.status_code == 200:
            reply = resp.json()["message"]["content"].strip()
            print(f"  ✓ Chat model   : {LLM_CHAT_MODEL}  →  {reply}")
        else:
            print(f"  ✗ Chat model   : HTTP {resp.status_code}")
            return False
    except Exception as e:
        print(f"  ✗ Chat model   : {e}")
        return False

    # Test embedding model
    embed_url = f"{url}/api/embeddings"
    payload = {"model": EMBD_MODEL, "prompt": "test"}
    try:
        resp = requests.post(embed_url, json=payload, timeout=15)
        if resp.status_code == 200:
            dim = len(resp.json().get("embedding", []))
            print(f"  ✓ Embed model  : {EMBD_MODEL}  →  dim={dim}")
        else:
            print(f"  ✗ Embed model  : HTTP {resp.status_code}")
            return False
    except Exception as e:
        print(f"  ✗ Embed model  : {e}")
        return False

    return True


def test_neo4j():
    """Test Neo4j database connectivity."""
    print(f"\n{'='*50}")
    print(f"NEO4J  —  {NEO4J_URI}")
    print(f"{'='*50}")

    try:
        from neo4j import GraphDatabase
    except ImportError:
        print("  ✗ neo4j Python driver not installed")
        print("    pip install neo4j")
        return False

    try:
        driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USERNAME, NEO4J_PASSWORD),
        )
        driver.verify_connectivity()
        with driver.session() as session:
            result = session.run("RETURN 1 AS n")
            val = result.single()["n"]
            print(f"  ✓ Connected     : user={NEO4J_USERNAME}")
            print(f"  ✓ Query test    : RETURN 1 → {val}")

            # Count existing nodes
            counts = session.run(
                "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS cnt "
                "ORDER BY cnt DESC LIMIT 5"
            )
            records = list(counts)
            if records:
                print(f"  ✓ Graph nodes   :")
                for r in records:
                    print(f"      {r['label']}: {r['cnt']}")
            else:
                print(f"  ○ Graph is empty (run ingestion first)")
        driver.close()
        return True
    except Exception as e:
        print(f"  ✗ Connection failed: {e}")
        return False


if __name__ == "__main__":
    print("\n🔍  Graph RAG — Connection Tests\n")

    ollama_ok = test_ollama()
    neo4j_ok = test_neo4j()

    print(f"\n{'='*50}")
    print(f"SUMMARY")
    print(f"{'='*50}")
    print(f"  Ollama : {'✓ OK' if ollama_ok else '✗ FAIL'}")
    print(f"  Neo4j  : {'✓ OK' if neo4j_ok else '✗ FAIL'}")
    print()

    sys.exit(0 if (ollama_ok and neo4j_ok) else 1)

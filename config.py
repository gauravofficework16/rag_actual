"""
Graph RAG - Configuration
Loads all settings from .env file
"""

import os
from dotenv import load_dotenv

load_dotenv()

# Ollama Server
OLLAMA_IP = os.getenv("OLLAMA_IP", "172.17.54.24")
PORT = os.getenv("OLLAMA_PORT", "11434")
OLLAMA_HOST = f"http://{OLLAMA_IP}:{PORT}"

# Models
EMBD_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest")
LLM_CHAT_MODEL = os.getenv("LLM_CHAT_MODEL", "gpt-oss:20b")

# Neo4j
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "your_password_here")

# Paths
PDF_PATH = os.getenv("PDF_PATH", "data/ExplosivesRules2008.pdf")
FAISS_INDEX_DIR = os.getenv("FAISS_INDEX_DIR", "indices/faiss_index")

# Processing
SEMANTIC_CHUNK_THRESHOLD = float(os.getenv("SEMANTIC_CHUNK_THRESHOLD", "1.25"))
RETRIEVER_TOP_K = int(os.getenv("RETRIEVER_TOP_K", "10"))
RERANKER_TOP_N = int(os.getenv("RERANKER_TOP_N", "5"))

# Set env for LangChain
os.environ["OLLAMA_HOST"] = OLLAMA_HOST

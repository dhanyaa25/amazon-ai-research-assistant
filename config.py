"""Uses the existing parent Generative_AI/.env, without embedding secrets."""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "07_rag" / "10_amazon_business_rag"
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(BASE_DIR / ".env")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
COHERE_MODEL = os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5")


def gemini_client():
    from google import genai
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Gemini API key not found. Keep your existing .env file in Generative_AI.")
    return genai.Client(api_key=key)

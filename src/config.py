"""Configuration module for environment validation, model defaults, and retrieval thresholds."""

import os
from dotenv import load_dotenv

load_dotenv()

PLACEHOLDER_KEY = "your_api_key_here"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBED_MODEL = "gemini-embedding-001"
DEFAULT_SIMILARITY_THRESHOLD = 0.72


def get_gemini_api_key():
    """Retrieve and validate the Gemini API credential from environment variables.

    Loads environment configuration through python_dotenv, strips whitespace,
    rejects missing or placeholder strings, and raises RuntimeError without
    exposing credential contents.
    """
    raw_key = os.getenv("GEMINI_API_KEY")
    if raw_key is None:
        raise RuntimeError("GEMINI_API_KEY environment variable is not configured")

    sanitized_key = raw_key.strip()
    if not sanitized_key:
        raise RuntimeError("GEMINI_API_KEY environment variable contains only whitespace")

    if sanitized_key == PLACEHOLDER_KEY:
        raise RuntimeError("GEMINI_API_KEY is configured with placeholder value")

    return sanitized_key


def get_model_name():
    """Return the configured chat generation model identifier with fallback."""
    configured = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip()
    return configured or DEFAULT_MODEL


def get_embed_model_name():
    """Return the configured embedding model identifier with fallback."""
    configured = os.getenv("GEMINI_EMBED_MODEL", DEFAULT_EMBED_MODEL).strip()
    return configured or DEFAULT_EMBED_MODEL


def get_similarity_threshold():
    """Return the minimum cosine similarity threshold for confident policy matches."""
    raw_threshold = os.getenv("POLICY_SIMILARITY_THRESHOLD", "").strip()
    if not raw_threshold:
        return DEFAULT_SIMILARITY_THRESHOLD
    parsed = float(raw_threshold)
    if not 0.0 <= parsed <= 1.0:
        raise ValueError("POLICY_SIMILARITY_THRESHOLD must be between 0.0 and 1.0")
    return parsed

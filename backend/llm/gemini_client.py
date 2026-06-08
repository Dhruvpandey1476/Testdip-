"""
Shared Gemini Client — Used by all 3 pipelines + judge.
Uses google.genai SDK with thinking disabled for token efficiency.

Features:
- Retry with exponential backoff for 503/transient API errors (up to 3 retries)
- Automatic fallback to GROQ when all Gemini retries are exhausted
- Graceful error messages instead of raw crashes
"""

import os
import time
import logging
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent.parent / ".env", override=True)
logger = logging.getLogger(__name__)

_client = None
GEMINI_MODEL_NAME = (os.getenv("GEMINI_MODEL", "gemini-2.5-flash") or "").strip()

# Retry configuration
MAX_RETRIES = 3
BASE_BACKOFF_SECONDS = 1.0  # 1s, 2s, 4s exponential backoff

# Track which provider is being used for logging
_last_provider_used = "gemini"


def _get_client():
    """Lazily initialize Genai client."""
    global _client
    if _client is None:
        from google import genai
        api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment.")
        _client = genai.Client(api_key=api_key)
        logger.info(f"Gemini client initialized: {GEMINI_MODEL_NAME}")
    return _client


def _is_retryable_error(error: Exception) -> bool:
    """Check if an error is transient and worth retrying."""
    error_str = str(error).lower()
    # 503 Service Unavailable, 429 Rate Limit, 500 Internal Server Error
    retryable_codes = ["503", "429", "500", "service unavailable", "rate limit",
                       "resource exhausted", "overloaded", "temporarily unavailable",
                       "deadline exceeded", "internal error", "quota"]
    return any(code in error_str for code in retryable_codes)


def _call_gemini_with_retry(
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    use_json_schema: bool,
) -> dict:
    """
    Attempt Gemini API call with exponential backoff retry.
    Raises the last exception if all retries are exhausted.
    """
    from google.genai import types

    client = _get_client()

    config_kwargs = {
        "temperature": temperature,
        "max_output_tokens": max_tokens,
        "system_instruction": system_prompt,
        "thinking_config": types.ThinkingConfig(thinking_budget=0),
    }

    # Only use JSON schema for GraphRAG to force 3-bullet format
    if use_json_schema:
        response_schema = {
            "type": "object",
            "properties": {
                "bullets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "Exactly 3 bullet points"
                }
            },
            "required": ["bullets"]
        }
        config_kwargs["response_mime_type"] = "application/json"
        config_kwargs["response_schema"] = response_schema

    config = types.GenerateContentConfig(**config_kwargs)

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL_NAME,
                contents=user_prompt,
                config=config,
            )
            # Success — return raw response
            return response

        except Exception as e:
            last_error = e
            if attempt < MAX_RETRIES and _is_retryable_error(e):
                backoff = BASE_BACKOFF_SECONDS * (2 ** (attempt - 1))
                logger.warning(
                    f"⚠️ Gemini API error (attempt {attempt}/{MAX_RETRIES}): {e}. "
                    f"Retrying in {backoff:.1f}s..."
                )
                time.sleep(backoff)
            elif attempt < MAX_RETRIES:
                # Non-retryable error but still have attempts — try once more
                logger.warning(
                    f"⚠️ Gemini API error (attempt {attempt}/{MAX_RETRIES}): {e}. "
                    f"Non-retryable error, but trying once more..."
                )
                time.sleep(0.5)
            else:
                logger.error(
                    f"❌ Gemini API failed after {MAX_RETRIES} attempts: {e}"
                )

    raise last_error


def gemini_generate(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.1,
    max_tokens: int = 1024,
    use_json_schema: bool = False,
) -> dict:
    """
    Generate a response using Gemini API with:
    - Thinking disabled for token efficiency
    - Retry with exponential backoff on transient errors
    - Automatic fallback to GROQ if Gemini is completely down
    """
    global _last_provider_used
    import json
    import re

    # ── Attempt 1: Gemini with retries ────────────────────────────────────────
    try:
        response = _call_gemini_with_retry(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            use_json_schema=use_json_schema,
        )

        _last_provider_used = "gemini"

        usage = response.usage_metadata
        prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
        completion_tokens = getattr(usage, "candidates_token_count", 0) or 0

        # Parse JSON response if applicable
        answer = response.text

        if use_json_schema:
            # Try JSON parsing first
            try:
                data = json.loads(response.text)
                bullets = data.get("bullets", [])[:3]
                answer = '\n'.join([f"• {b}" for b in bullets])
                logger.info(f"✅ JSON schema parsed: {len(bullets)} bullets")
            except Exception:
                # Fallback: extract bullet points using regex
                try:
                    # Look for quoted strings that are likely bullets
                    matches = re.findall(r'"([^"]{20,})"', response.text)
                    if matches:
                        bullets = matches[:3]
                        answer = '\n'.join([f"• {b}" for b in bullets])
                        logger.info(f"✅ Extracted {len(bullets)} bullets from JSON")
                    else:
                        answer = response.text
                        logger.warning(f"⚠️ Could not parse JSON schema, using raw: {response.text[:100]}")
                except Exception:
                    answer = response.text
                    logger.error(f"❌ All parsing failed, raw response: {response.text[:200]}")

        return {
            "answer": answer,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }

    except Exception as gemini_error:
        # ── Attempt 2: Fallback to GROQ ───────────────────────────────────────
        logger.warning(
            f"🔄 Gemini unavailable ({type(gemini_error).__name__}: {gemini_error}). "
            f"Falling back to GROQ ({os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile')})..."
        )

        try:
            from .groq_client import groq_generate

            result = groq_generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                use_json_schema=use_json_schema,
            )
            _last_provider_used = "groq"
            logger.info("✅ GROQ fallback succeeded")
            return result

        except Exception as groq_error:
            # ── Both providers failed — return graceful error ─────────────────
            logger.error(
                f"❌ Both Gemini and GROQ failed.\n"
                f"   Gemini: {gemini_error}\n"
                f"   GROQ: {groq_error}"
            )
            _last_provider_used = "none"

            # Return a structured error response instead of crashing
            return {
                "answer": (
                    "⚠️ I'm temporarily unable to generate a response. "
                    "Both AI providers (Gemini and GROQ) are currently unavailable. "
                    "Please try again in a few moments."
                ),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }


def get_last_provider() -> str:
    """Return which provider was used for the last generation call."""
    return _last_provider_used


def count_tokens_gemini(text: str) -> int:
    """Count tokens using Gemini's native tokenizer."""
    try:
        client = _get_client()
        result = client.models.count_tokens(model=GEMINI_MODEL_NAME, contents=text)
        return result.total_tokens
    except Exception as e:
        logger.warning(f"Token counting failed: {e}. Using estimate.")
        # Rough fallback: ~4 chars per token
        return len(text) // 4

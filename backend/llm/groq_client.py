"""
GROQ Fallback Client — Used when Gemini API is unavailable.
Provides the same interface as gemini_generate() for seamless fallback.
"""

import os
import json
import logging
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent.parent / ".env", override=True)
logger = logging.getLogger(__name__)

_groq_client = None
GROQ_MODEL_NAME = (os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile") or "").strip()


def _get_groq_client():
    """Lazily initialize Groq client."""
    global _groq_client
    if _groq_client is None:
        from groq import Groq
        api_key = (os.getenv("GROQ_API_KEY") or "").strip()
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in environment.")
        _groq_client = Groq(api_key=api_key)
        logger.info(f"Groq fallback client initialized: {GROQ_MODEL_NAME}")
    return _groq_client


def groq_generate(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.1,
    max_tokens: int = 1024,
    use_json_schema: bool = False,
) -> dict:
    """
    Generate a response using Groq API.
    Mirrors the gemini_generate() return format for drop-in fallback.
    """
    import re

    client = _get_groq_client()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    # If JSON schema is requested, instruct the model to return JSON
    if use_json_schema:
        messages[0]["content"] += (
            '\n\nYou MUST respond with ONLY a valid JSON object in this exact format: '
            '{"bullets": ["point 1", "point 2", "point 3"]}. '
            'No other text, no markdown, just the JSON object.'
        )

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL_NAME,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        choice = response.choices[0]
        answer = choice.message.content or ""

        prompt_tokens = getattr(response.usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(response.usage, "completion_tokens", 0) or 0

        # Parse JSON response if applicable
        if use_json_schema:
            try:
                # Strip markdown wrappers if present
                clean = answer.strip()
                if clean.startswith("```"):
                    clean = re.sub(r"^```(?:json)?\s*", "", clean)
                    clean = re.sub(r"\s*```$", "", clean)
                data = json.loads(clean)
                bullets = data.get("bullets", [])[:3]
                answer = '\n'.join([f"• {b}" for b in bullets])
                logger.info(f"✅ GROQ JSON parsed: {len(bullets)} bullets")
            except Exception:
                # Fallback: extract bullet points using regex
                matches = re.findall(r'"([^"]{20,})"', answer)
                if matches:
                    bullets = matches[:3]
                    answer = '\n'.join([f"• {b}" for b in bullets])
                    logger.info(f"✅ GROQ extracted {len(bullets)} bullets")
                else:
                    logger.warning(f"⚠️ GROQ: Could not parse JSON, using raw response")

        return {
            "answer": answer,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }

    except Exception as e:
        logger.error(f"❌ GROQ generation failed: {e}")
        raise

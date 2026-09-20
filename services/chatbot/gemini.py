"""OpenRouter client (OpenAI-compatible) with retry logic.

Kept the module name `gemini` for backwards compatibility with existing imports.
The chat model is reached over the OpenAI-compatible /chat/completions endpoint,
configured via the LLM_BASE_URL / LLM_API_KEY / LLM_MODEL environment variables
(defaults point at OpenRouter).
"""

import os
import time
import httpx
from dotenv import load_dotenv

from utils import config

load_dotenv()

BASE_URL = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
API_KEY = os.environ.get("LLM_API_KEY", "")
MODEL = os.environ.get("LLM_MODEL", "google/gemini-2.0-flash-exp:free")


def generate_content(prompt, tools=None):
    """Send a prompt to the LLM and return the response text.

    Args:
        prompt: Either a string (rendered chat history) or a list. Lists of strings
            are joined; multimodal lists (dicts with mime_type/data + text) are
            converted into an OpenAI-style multimodal message.
        tools: Ignored (kept for interface compatibility).

    Returns:
        Object with a ``.text`` attribute on success, ``None`` on failure.
    """
    messages = [{"role": "system", "content": config.SYSTEM_INSTRUCTION}]
    messages.append({"role": "user", "content": _build_user_content(prompt)})

    retries = 0
    max_retries = 3
    while retries < max_retries:
        try:
            resp = httpx.post(
                f"{BASE_URL}/chat/completions",
                json={"model": MODEL, "messages": messages},
                headers={"Authorization": f"Bearer {API_KEY}"},
                timeout=60,
            )
            if resp.status_code == 429:
                retries += 1
                wait = 2 ** retries
                print(f"Rate limit hit. Retrying in {wait}s... ({retries}/{max_retries})")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            return type("Response", (), {"text": text})()
        except httpx.HTTPStatusError as e:
            retries += 1
            wait = 2 ** retries
            print(f"HTTP {e.response.status_code}. Retrying in {wait}s... ({retries}/{max_retries})")
            time.sleep(wait)
        except Exception as e:
            print(f"Unexpected LLM error: {e}")
            retries += 1
            if retries >= max_retries:
                break
            time.sleep(2 ** retries)

    print("Max retries reached for LLM API.")
    return None


def _build_user_content(prompt):
    """Normalise the various prompt shapes used across skills into message content."""
    if isinstance(prompt, str):
        return prompt

    if isinstance(prompt, list):
        # Pure list of strings -> plain text.
        if all(isinstance(p, str) for p in prompt):
            return "\n".join(prompt)

        # Multimodal list: dicts with {"mime_type", "data"} (base64) become image_url
        # parts, plain strings become text parts. This matches the shape produced by
        # chatbot.get_image_prompt.
        parts = []
        for p in prompt:
            if isinstance(p, dict) and "data" in p:
                mime = p.get("mime_type", "image/jpeg")
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{p['data']}"},
                })
            elif isinstance(p, str):
                parts.append({"type": "text", "text": p})
        return parts if parts else str(prompt)

    return str(prompt)

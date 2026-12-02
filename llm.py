"""Prompt building and the call to the Gemini API (free tier), with timeout, retry and fallback models."""
import os
import time

RULES = """You are NalamAI, a health information assistant.
Answer the question using ONLY the numbered context passages below.
- Cite the passages you used like [1] or [2].
- If the context does not contain the answer, reply exactly: "I couldn't find this in my documents."
- Do not diagnose, do not suggest medicine doses, and do not guess.
- Keep the answer short and in simple English.
- End with: "This is general information, not medical advice. Please consult a doctor."
"""

# Model names change often. Check Google AI Studio / models.list() and edit this list.
# Lightest (fastest) model first; if it is busy (503), rate limited (429) or too slow, the next one is tried.
MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"]
RETRIES_PER_MODEL = 1       # one extra try per model
REQUEST_TIMEOUT_MS = 20000  # give up on a single call after 20 seconds
TOTAL_BUDGET_SECONDS = 60   # never make the user wait longer than this overall


def build_prompt(question, hits):
    context = "\n\n".join(
        f"[{i}] (source: {h['source']}, page {h['page']})\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )
    return f"{RULES}\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"


def _is_temporary(error):
    text = str(error).lower()
    return any(w in text for w in ("503", "unavailable", "429", "resource_exhausted", "timeout", "timed out", "deadline"))


def ask_gemini(question, hits, api_key, model=None):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key,
                          http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))
    prompt = build_prompt(question, hits)

    preferred = model or os.getenv("GEMINI_MODEL")
    models = ([preferred] if preferred else []) + [m for m in MODELS if m != preferred]

    started = time.time()
    last_error = None
    for name in models:
        for attempt in range(RETRIES_PER_MODEL + 1):
            if time.time() - started > TOTAL_BUDGET_SECONDS:
                raise RuntimeError(f"The AI service is too slow right now. Last error: {last_error}")
            try:
                return client.models.generate_content(model=name, contents=prompt).text
            except Exception as error:  # busy server, rate limit, timeout, wrong model name...
                last_error = f"{name}: {error}"
                print("Gemini call failed ->", last_error)  # shows up in Manage app logs
                if _is_temporary(error) and attempt < RETRIES_PER_MODEL:
                    time.sleep(2)
                    continue
                break  # move on to the next model
    raise RuntimeError(f"All models failed. Last error: {last_error}")

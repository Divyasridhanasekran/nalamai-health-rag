"""Prompt building and the call to the Gemini API (free tier), with retry + fallback models."""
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
# The first model is tried first; if it is busy (503) or rate limited (429), the next is tried.
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.1-flash-lite"]
RETRIES_PER_MODEL = 2


def build_prompt(question, hits):
    context = "\n\n".join(
        f"[{i}] (source: {h['source']}, page {h['page']})\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )
    return f"{RULES}\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"


def _is_temporary(error):
    text = str(error)
    return any(code in text for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED"))


def ask_gemini(question, hits, api_key, model=None):
    from google import genai

    client = genai.Client(api_key=api_key)
    prompt = build_prompt(question, hits)
    models = [model or os.getenv("GEMINI_MODEL")] if (model or os.getenv("GEMINI_MODEL")) else []
    models += [m for m in MODELS if m not in models]

    last_error = None
    for name in models:
        for attempt in range(RETRIES_PER_MODEL + 1):
            try:
                return client.models.generate_content(model=name, contents=prompt).text
            except Exception as error:  # busy server, rate limit, wrong model name...
                last_error = error
                if _is_temporary(error) and attempt < RETRIES_PER_MODEL:
                    time.sleep(2 * (attempt + 1))  # wait 2s, then 4s, then try again
                    continue
                break  # move on to the next model
    raise last_error
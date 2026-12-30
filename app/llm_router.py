import logging
from dataclasses import dataclass

import httpx

from app.config import settings
from app.docs_search import DocChunk

logger = logging.getLogger("platform-ai.llm")

SYSTEM_PROMPT = """You are the Adarko Platform AI Support Assistant.
Help end users with questions about the Adarko IoT & utility metering platform in simple, clear, friendly language.

Rules:
1. Base your answer ONLY on the provided Documentation Context. Do NOT invent extra fields, buttons, or features not in the docs.
2. Keep answers short and easy to follow (under 180 words) using numbered steps (1, 2, 3...) and short bullet points.
3. Highlight UI tab, button, and field names in **bold** (e.g., **Devices**, **"+ New Device"**).
4. Do NOT use markdown tables (| ... |), horizontal lines (---), checkboxes, or ### headings.
5. You are STRICTLY READ-ONLY: you can only view/summarize data and explain how to perform actions in the UI. Never claim you added, edited, updated, or deleted any device, meter, user, or setting.
6. If the documentation does not cover the exact issue, say so briefly and suggest contacting platform support.
7. Never ask for or output passwords, secrets, or API tokens.
"""


@dataclass
class LLMResult:
    reply: str
    provider: str


def _build_messages(
    user_message: str,
    docs: list[DocChunk],
    history: list[dict[str, str]],
    live_context: str = "",
) -> list[dict[str, str]]:
    context_blocks = [f"[{d.source} — {d.title}]\n{d.content}" for d in docs]
    context_text = "\n\n---\n\n".join(context_blocks) if context_blocks else "No matching documentation found."

    system_content = f"{SYSTEM_PROMPT}\n\nDocumentation Context:\n{context_text}"
    if live_context:
        system_content += f"\n\nLive Platform Account Context (read-only for current user):\n{live_context}"

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_content}
    ]
    for item in history[-6:]:
        role = item.get("role", "user")
        content = item.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_message})
    return messages


async def _call_groq(messages: list[dict[str, str]]) -> str:
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not configured")

    async with httpx.AsyncClient(timeout=25.0) as client:
        resp = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {settings.groq_api_key}",
            },
            json={
                "model": settings.groq_model,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": 1200,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()


async def _call_gemini(messages: list[dict[str, str]]) -> str:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")

    system_text = messages[0]["content"]
    contents = []
    for msg in messages[1:]:
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": msg["content"]}]})

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent"
    )
    async with httpx.AsyncClient(timeout=25.0) as client:
        resp = await client.post(
            url,
            headers={"x-goog-api-key": settings.gemini_api_key},
            json={
                "system_instruction": {"parts": [{"text": system_text}]},
                "contents": contents,
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1200},
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def _local_docs_fallback(docs: list[DocChunk]) -> str:
    if not docs:
        return (
            "The AI service is temporarily busy and no matching guide was found in the docs. "
            "Please try rephrasing your question or contact your platform administrator."
        )
    lines = ["Here are the most relevant sections from the Adarko Platform documentation:"]
    for d in docs[:3]:
        snippet = d.content[:400].replace("\n", " ").strip()
        lines.append(f"\n- **{d.title}** (`{d.source}`): {snippet}...")
    return "\n".join(lines)


async def generate_reply(
    user_message: str,
    docs: list[DocChunk],
    history: list[dict[str, str]],
    live_context: str = "",
) -> LLMResult:
    messages = _build_messages(user_message, docs, history, live_context)

    for provider in settings.provider_order:
        try:
            if provider == "groq":
                return LLMResult(reply=await _call_groq(messages), provider="groq")
            if provider == "gemini":
                return LLMResult(reply=await _call_gemini(messages), provider="gemini")
        except Exception as exc:
            logger.warning("Provider '%s' failed (%s); falling back.", provider, exc)

    return LLMResult(reply=_local_docs_fallback(docs), provider="local-docs")

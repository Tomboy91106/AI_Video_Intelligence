"""LLM-backed question answering over video evidence."""

import os
from typing import Any


def build_evidence_context(evidence: list[dict[str, Any]]) -> str:
    lines = []
    for item in evidence:
        timestamp = item.get("start_time_seconds", item.get("timestamp_seconds", "unknown"))
        end_timestamp = item.get("end_time_seconds")
        label = item.get("description", item.get("class_name", "observation"))
        confidence = item.get("confidence", "unknown")
        span = f"{timestamp}s–{end_timestamp}s" if end_timestamp is not None else f"{timestamp}s"
        lines.append(f"- {span}: {label} (confidence: {confidence})")
    return "\n".join(lines) or "No evidence has been extracted yet."


def answer_question(question: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    """Answer using Groq when configured, otherwise return a useful setup response."""
    context = build_evidence_context(evidence)
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        return {
            "answer": "The chat layer is ready, but GROQ_API_KEY is not configured yet. I received your question and can answer it once video evidence is available.",
            "evidence": evidence,
            "provider": "configuration_pending",
        }

    from groq import Groq

    client = Groq(api_key=api_key)
    try:
        response = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            temperature=0.1,
            messages=[
            {
                "role": "system",
                "content": (
                    "You answer questions about video evidence. Use only the supplied evidence. "
                    "Do not invent events or identities. Include timestamps when available and "
                    "state clearly when the evidence is insufficient."
                ),
            },
            {
                "role": "user",
                "content": f"Evidence:\n{context}\n\nQuestion: {question}",
            },
            ],
        )
    except Exception as error:
        return {
            "answer": f"The evidence was retrieved, but the Groq model request failed: {error}. You can still verify the timestamps below.",
            "evidence": evidence,
            "provider": "groq_error",
        }

    return {
        "answer": response.choices[0].message.content,
        "evidence": evidence,
        "provider": "groq",
    }

"""LLM-backed question answering over video evidence."""

import os
import re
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


def _is_people_count_question(question: str) -> bool:
    normalized = question.lower()
    return (
        ("how many" in normalized and any(term in normalized for term in ("people", "person", "persons")))
        or "number of people" in normalized
        or "people detected" in normalized
        or "count of people" in normalized
    )


def _is_people_list_question(question: str) -> bool:
    normalized = question.lower()
    return (
        any(phrase in normalized for phrase in ("list every", "list all", "every person", "each person", "visible time range"))
        and any(term in normalized for term in ("people", "person", "persons"))
    )


def _person_presence(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    people: dict[str, dict[str, Any]] = {}
    for item in evidence:
        subject = str(item.get("subject") or item.get("subject_label") or "")
        if item.get("event_type") == "presence" and (
            item.get("class_name") == "person" or re.fullmatch(r"person_\d+", subject)
        ):
            people.setdefault(subject, item)
    return sorted(people.values(), key=lambda item: item.get("start_time_seconds", 0))


def _format_people_answer(ordered: list[dict[str, Any]], heading: str) -> str:
    if not ordered:
        return (
            "**No unique tracked people found**\n\n"
            "The supplied detector evidence contains no person IDs. This does not prove that no people are visible; the detector may have missed them."
        )

    rows = "\n".join(
        f"| {item['subject']} | {float(item.get('start_time_seconds', 0)):.1f}s–{float(item.get('end_time_seconds', item.get('start_time_seconds', 0))):.1f}s |"
        for item in ordered
    )
    return (
        f"**{heading}**\n\n"
        "| Person | Visible time range |\n"
        "|---|---|\n"
        f"{rows}\n\n"
        "**Important:** These are unique tracker IDs, not a guaranteed headcount of every visible person. "
        "Occlusion or missed/merged detections can make the tracker count lower. Verify the labelled video at these timestamps."
    )


def _answer_people_count(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = _person_presence(evidence)
    answer = _format_people_answer(ordered, f"People detected: {len(ordered)} unique tracked IDs")
    return {"answer": answer, "evidence": evidence, "provider": "deterministic_tracker_count"}


def _answer_people_list(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = _person_presence(evidence)
    answer = _format_people_answer(ordered, f"Visible time ranges: {len(ordered)} tracked people")
    return {"answer": answer, "evidence": evidence, "provider": "deterministic_tracker_list"}


def answer_question(question: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    """Answer using Groq when configured, otherwise return a useful setup response."""
    if _is_people_count_question(question):
        return _answer_people_count(evidence)
    if _is_people_list_question(question):
        return _answer_people_list(evidence)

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
                    "state clearly when the evidence is insufficient. A unique tracker ID is "
                    "not the same thing as a guaranteed count of every visible person; never "
                    "present a tracker count as a definitive headcount."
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

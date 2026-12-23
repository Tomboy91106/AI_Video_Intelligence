"""Evidence indexing with a ChromaDB adapter and a lightweight fallback."""

from pathlib import Path
from typing import Any
import os


class EvidenceSearch:
    def __init__(self, directory: Path):
        self.directory = directory
        self.collection = None
        try:
            # Never make API startup depend on network access. If BGE is already
            # cached locally, Chroma can still use it; otherwise the deterministic
            # lexical fallback below keeps upload and analysis available.
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            import chromadb
            from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

            embedding_function = SentenceTransformerEmbeddingFunction(
                model_name="BAAI/bge-small-en-v1.5"
            )
            self.client = chromadb.PersistentClient(path=str(directory / "chroma"))
            self.collection = self.client.get_or_create_collection(
                "video_events", embedding_function=embedding_function
            )
        except Exception:
            self.client = None

    def index(self, video_id: str, events: list[dict[str, Any]]) -> None:
        if not self.collection or not events:
            return
        ids = [f"{video_id}_{index}" for index in range(len(events))]
        documents = [event["description"] for event in events]
        metadata = [{"video_id": video_id, "timestamp": event["start_time_seconds"]} for event in events]
        try:
            self.collection.upsert(ids=ids, documents=documents, metadatas=metadata)
        except Exception:
            # Chroma's optional embedding stack can be unavailable or version-incompatible.
            # Evidence remains fully usable through the deterministic local fallback.
            self.collection = None

    def query(self, video_id: str, question: str, events: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
        # A headcount must see every presence event. Semantic retrieval is useful
        # for focused questions, but returning only the top few rows can make a
        # six-person video look like it contains three people.
        normalized = question.lower()
        count_question = (
            ("how many" in normalized and any(term in normalized for term in ("people", "person", "persons")))
            or "number of people" in normalized
            or "people detected" in normalized
            or "count of people" in normalized
        )
        list_question = (
            any(phrase in normalized for phrase in ("list every", "list all", "every person", "each person", "visible time range"))
            and any(term in normalized for term in ("people", "person", "persons"))
        )
        if count_question or list_question:
            return events

        if self.collection:
            try:
                result = self.collection.query(query_texts=[question], n_results=limit, where={"video_id": video_id})
                descriptions = set((result.get("documents") or [[]])[0])
                return [event for event in events if event["description"] in descriptions]
            except Exception:
                self.collection = None
        terms = {term.lower() for term in question.split() if len(term) > 2}
        ranked = sorted(events, key=lambda event: sum(term in event["description"].lower() for term in terms), reverse=True)
        return ranked[:limit]

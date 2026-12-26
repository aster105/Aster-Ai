"""Local SQLite + NumPy vector database for persistent semantic memory."""

from __future__ import annotations

import logging
import hashlib
import time
import re
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

from .llm_client import LMStudioClient, LMStudioError
from .storage import Storage

logger = logging.getLogger(__name__)


def should_auto_index(text: str, selective: bool = True) -> bool:
    if not selective: return True
    return bool(re.search(r"\b(remember|please save|my preference|i prefer|for this project|project uses)\b", text, re.I))


def is_sensitive_memory(text: str) -> bool:
    return bool(re.search(r"\b(password|passphrase|secret|api key|access token|ssn|social security|credit card)\b", text, re.I))


@dataclass
class MemoryHit:
    id: int
    text: str
    kind: str
    score: float
    embedding_model: str
    source_conversation_id: str
    created_at: str
    category: str = "long_term_fact"


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return vec
    return vec / norm


class SemanticMemory:
    """Lightweight offline semantic memory backed by SQLite + float32 cosine search.

    Designed specifically for 8GB RAM systems: zero heavy vector DB daemon overhead,
    sub-millisecond search across thousands of memories using LM Studio embeddings.
    """

    def __init__(self, storage: Storage, client: LMStudioClient) -> None:
        self.storage = storage
        self.client = client
        self._embedding_cache: dict[tuple[str, str], np.ndarray] = {}

    def _embed_one(
        self,
        text: str,
        embedding_model_id: str,
        unload_after: bool = False,
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> np.ndarray:
        key = (embedding_model_id, hashlib.sha256(text.encode("utf-8")).hexdigest())
        if key in self._embedding_cache:
            return self._embedding_cache[key].copy()
        # Embedding models are tiny (84MB - 333MB), so we keep single_llm_mode=False for them.
        model_info = self.client.ensure_single_llm_loaded(
            embedding_model_id,
            single_llm_mode=False,
            context_length=2048,
            status_cb=status_cb,
        )
        vecs = self.client.embed(model_info.id, [text])
        if unload_after:
            try:
                self.client.unload_model(model_info)
            except Exception as exc:
                logger.debug("Optional embedding unload skipped: %s", exc)
        arr = np.asarray(vecs[0], dtype=np.float32)
        result = _normalize(arr)
        if len(self._embedding_cache) >= 128:
            self._embedding_cache.pop(next(iter(self._embedding_cache)))
        self._embedding_cache[key] = result.copy()
        return result

    def add_memory(
        self,
        text: str,
        embedding_model_id: str,
        kind: str = "fact",
        source_conversation_id: str = "",
        source_message_id: Optional[int] = None,
        unload_after: bool = False,
        status_cb: Optional[Callable[[str], None]] = None,
        category: Optional[str] = None,
        relevance: float = 0.5,
        sensitive: bool = False,
    ) -> int:
        clean = " ".join(text.strip().split())
        if not clean:
            raise ValueError("Cannot store an empty memory.")
        # Truncate very long entries so embedding stays within 2048-token embedding context.
        clipped = clean[:2400]
        fingerprint = hashlib.sha256(" ".join(clipped.lower().split()).encode()).hexdigest()
        if self.storage._conn.execute("SELECT 1 FROM memory_tombstones WHERE fingerprint=?", (fingerprint,)).fetchone():
            return 0
        vec = self._embed_one(
            clipped,
            embedding_model_id,
            unload_after=unload_after,
            status_cb=status_cb,
        )
        return self.storage.insert_memory(
            text=clipped,
            embedding_model=embedding_model_id,
            dims=int(vec.shape[0]),
            vector_bytes=vec.tobytes(),
            kind=kind,
            source_conversation_id=source_conversation_id,
            source_message_id=source_message_id,
            category=category or kind,
            relevance=relevance,
            sensitive=sensitive,
        )

    def search(
        self,
        query: str,
        embedding_model_id: str,
        top_k: int = 4,
        min_score: float = 0.35,
        unload_after: bool = False,
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> List[MemoryHit]:
        rows = self.storage.fetch_memories(embedding_model=embedding_model_id)
        if not rows or not query.strip():
            return []

        q_vec = self._embed_one(
            query.strip()[:1200],
            embedding_model_id,
            unload_after=unload_after,
            status_cb=status_cb,
        )

        hits: List[tuple[float, MemoryHit]] = []
        for row in rows:
            dims = int(row["dims"])
            if dims != q_vec.shape[0]:
                continue
            mat = np.frombuffer(row["vector"], dtype=np.float32)
            if mat.shape[0] != dims:
                continue
            score = float(np.dot(q_vec, _normalize(mat)))
            if score >= min_score:
                age_days = max(0.0, (time.time() - __import__("datetime").datetime.fromisoformat(row["created_at"].replace("Z", "+00:00")).timestamp()) / 86400)
                recency = 1.0 / (1.0 + age_days / 30.0)
                relevance = float(row["relevance"]) if "relevance" in row.keys() else 0.5
                combined = score * 0.65 + relevance * 0.25 + recency * 0.10
                hits.append(
                    (combined,
                    MemoryHit(
                        id=int(row["id"]),
                        text=row["text"],
                        kind=row["kind"],
                        score=score,
                        embedding_model=row["embedding_model"],
                        source_conversation_id=row["source_conversation_id"] or "",
                        created_at=row["created_at"],
                        category=row["category"] if "category" in row.keys() else row["kind"],
                    ))
                )

        hits.sort(key=lambda h: h[0], reverse=True)
        return [hit for _, hit in hits[: max(1, int(top_k))]]

    def edit_memory(self, memory_id: int, text: str, embedding_model_id: str, status_cb=None) -> None:
        clean = " ".join(text.strip().split())
        if not clean: raise ValueError("Memory text cannot be empty.")
        vec = self._embed_one(clean[:2400], embedding_model_id, status_cb=status_cb)
        self.storage.update_memory_embedding(memory_id, clean[:2400], embedding_model_id, int(vec.size), vec.tobytes())

    def list_all(self, embedding_model_id: Optional[str] = None) -> List[MemoryHit]:
        rows = self.storage.fetch_memories(embedding_model=embedding_model_id)
        return [
            MemoryHit(
                id=int(r["id"]),
                text=r["text"],
                kind=r["kind"],
                score=1.0,
                embedding_model=r["embedding_model"],
                source_conversation_id=r["source_conversation_id"] or "",
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def reindex_all(
        self,
        new_embedding_model_id: str,
        status_cb: Optional[Callable[[str], None]] = None,
        cancel_event=None,
        batch_size: int = 8,
    ) -> int:
        """Re-embed all existing memory texts using the newly selected embedding model."""
        rows = self.storage.fetch_memories(embedding_model=None)
        if not rows:
            return 0
        texts = [str(r["text"]) for r in rows]
        kinds = [str(r["kind"]) for r in rows]
        convs = [str(r["source_conversation_id"] or "") for r in rows]
        msg_ids = [r["source_message_id"] for r in rows]

        model_info = self.client.ensure_single_llm_loaded(
            new_embedding_model_id,
            single_llm_mode=False,
            context_length=2048,
            status_cb=status_cb,
        )
        records = []
        size = max(1, min(32, int(batch_size)))
        for start in range(0, len(texts), size):
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Memory indexing cancelled; existing memories were preserved.")
            batch = texts[start:start + size]
            vectors = self.client.embed(model_info.id, batch)
            if len(vectors) != len(batch):
                raise LMStudioError("Embedding count mismatch during memory reindex.")
            for offset, vec in enumerate(vectors):
                arr = _normalize(np.asarray(vec, dtype=np.float32)); i = start + offset
                records.append({"text": texts[i], "kind": kinds[i], "conversation_id": convs[i], "message_id": msg_ids[i],
                                "embedding_model": model_info.id, "dims": int(arr.shape[0]), "vector": arr.tobytes()})
            if status_cb: status_cb(f"Embedded {len(records)} / {len(texts)} memories")
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Memory indexing cancelled; existing memories were preserved.")
        self.storage.replace_memories_transactional(records)
        return len(records)

"""Local SQLite + NumPy vector database for persistent semantic memory."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

from .llm_client import LMStudioClient, LMStudioError
from .storage import Storage

logger = logging.getLogger(__name__)


@dataclass
class MemoryHit:
    id: int
    text: str
    kind: str
    score: float
    embedding_model: str
    source_conversation_id: str
    created_at: str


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

    def _embed_one(
        self,
        text: str,
        embedding_model_id: str,
        unload_after: bool = False,
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> np.ndarray:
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
        return _normalize(arr)

    def add_memory(
        self,
        text: str,
        embedding_model_id: str,
        kind: str = "fact",
        source_conversation_id: str = "",
        source_message_id: Optional[int] = None,
        unload_after: bool = False,
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> int:
        clean = " ".join(text.strip().split())
        if not clean:
            raise ValueError("Cannot store an empty memory.")
        # Truncate very long entries so embedding stays within 2048-token embedding context.
        clipped = clean[:2400]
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

        hits: List[MemoryHit] = []
        for row in rows:
            dims = int(row["dims"])
            if dims != q_vec.shape[0]:
                continue
            mat = np.frombuffer(row["vector"], dtype=np.float32)
            if mat.shape[0] != dims:
                continue
            score = float(np.dot(q_vec, _normalize(mat)))
            if score >= min_score:
                hits.append(
                    MemoryHit(
                        id=int(row["id"]),
                        text=row["text"],
                        kind=row["kind"],
                        score=score,
                        embedding_model=row["embedding_model"],
                        source_conversation_id=row["source_conversation_id"] or "",
                        created_at=row["created_at"],
                    )
                )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[: max(1, int(top_k))]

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
        vectors = self.client.embed(model_info.id, texts)
        if len(vectors) != len(texts):
            raise LMStudioError("Embedding count mismatch during memory reindex.")

        self.storage.clear_memories(embedding_model=None)
        count = 0
        for text, kind, cid, mid, vec in zip(texts, kinds, convs, msg_ids, vectors):
            arr = _normalize(np.asarray(vec, dtype=np.float32))
            self.storage.insert_memory(
                text=text,
                embedding_model=model_info.id,
                dims=int(arr.shape[0]),
                vector_bytes=arr.tobytes(),
                kind=kind,
                source_conversation_id=cid,
                source_message_id=mid,
            )
            count += 1
        return count

"""LM Studio local API client with auto-discovery, single-LLM enforcement, and streaming."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional
from urllib.parse import urlparse

import httpx

from .config import DEFAULT_CONTEXT_LENGTH, SINGLE_LLM_MIN_SIZE_BYTES

logger = logging.getLogger(__name__)


class LMStudioError(RuntimeError):
    """Raised on local LM Studio connection or inference failures."""


@dataclass
class ModelInfo:
    """Normalized metadata for a model discovered from LM Studio."""

    id: str
    display_name: str
    model_type: str  # "llm" | "embedding" | "vlm"
    architecture: str = ""
    quantization: str = ""
    params_string: str = ""
    size_bytes: int = 0
    max_context_length: int = 0
    loaded: bool = False
    loaded_context_length: int = 0
    loaded_instance_ids: List[str] = field(default_factory=list)
    tool_use: bool = False
    vision: bool = False
    reasoning: bool = False
    publisher: str = ""

    @property
    def is_embedding(self) -> bool:
        return (
            self.model_type in ("embedding", "embeddings")
            or "embedding" in self.id.lower()
            or "nomic-embed" in self.id.lower()
        )

    @property
    def is_large_llm(self) -> bool:
        if self.is_embedding:
            return False
        if self.size_bytes > 0:
            return self.size_bytes >= SINGLE_LLM_MIN_SIZE_BYTES
        # Fallback when API omits size_bytes (e.g. /v1/models only)
        low = self.id.lower()
        if "phonon" in low or "270m" in low:
            return False
        return True

    @property
    def size_gb(self) -> float:
        return self.size_bytes / (1024 ** 3) if self.size_bytes else 0.0

    @property
    def short_label(self) -> str:
        if self.display_name:
            return self.display_name
        return self.id.split("/")[-1]


def _ensure_localhost_only(url: str) -> None:
    """Guarantee offline local-only operation unless explicitly localhost/loopback."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host not in ("localhost", "127.0.0.1", "::1"):
        raise LMStudioError(
            f"Offline safety policy blocked non-local endpoint: {url}. "
            "ASTER AI only connects to localhost/127.0.0.1."
        )


def _find_lms_cli() -> Optional[str]:
    found = shutil.which("lms")
    if found:
        return found
    candidate = Path(os.path.expanduser("~")) / ".lmstudio" / "bin" / "lms.exe"
    if candidate.exists():
        return str(candidate)
    return None


class LMStudioClient:
    """Client for LM Studio local REST API (/api/v1, /api/v0, /v1)."""

    def __init__(
        self,
        base_url: str = "http://localhost:1235",
        context_length: int = DEFAULT_CONTEXT_LENGTH,
        load_timeout: int = 120,
        request_timeout: int = 180,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3].rstrip("/")
        _ensure_localhost_only(self.base_url)

        self.context_length = int(context_length)
        self.load_timeout = int(load_timeout)
        self.request_timeout = int(request_timeout)
        self._load_lock = threading.Lock()
        self._lms_cli = _find_lms_cli()
        self._last_models: List[ModelInfo] = []

    def update_endpoint(
        self,
        base_url: str,
        context_length: int,
        load_timeout: int = 120,
        request_timeout: int = 180,
    ) -> None:
        clean = base_url.rstrip("/")
        if clean.endswith("/v1"):
            clean = clean[:-3].rstrip("/")
        _ensure_localhost_only(clean)
        self.base_url = clean
        self.context_length = int(context_length)
        self.load_timeout = int(load_timeout)
        self.request_timeout = int(request_timeout)

    def _http(self, timeout: float = 10.0) -> httpx.Client:
        # trust_env=False guarantees no proxy hijacking and strict offline localhost access.
        return httpx.Client(timeout=timeout, trust_env=False)

    # ── Health & Discovery ───────────────────────────────────────────────────

    def check_connection(self) -> bool:
        try:
            with self._http(timeout=3.0) as client:
                resp = client.get(f"{self.base_url}/v1/models")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def discover_models(self) -> List[ModelInfo]:
        """Auto-discover installed models and their live load state from LM Studio."""
        models: List[ModelInfo] = []

        # 1) Preferred: LM Studio v1 REST API (richest metadata + loaded_instances)
        try:
            with self._http(timeout=6.0) as client:
                resp = client.get(f"{self.base_url}/api/v1/models")
                if resp.status_code == 200:
                    payload = resp.json()
                    for item in payload.get("models", []):
                        quant = item.get("quantization")
                        quant_name = quant.get("name", "") if isinstance(quant, dict) else str(quant or "")
                        caps = item.get("capabilities") or {}
                        instances = item.get("loaded_instances") or []
                        instance_ids: List[str] = []
                        loaded_ctx = 0
                        for inst in instances:
                            if isinstance(inst, dict):
                                iid = str(inst.get("id") or inst.get("instance_id") or "")
                                if iid:
                                    instance_ids.append(iid)
                                cfg = inst.get("config") or {}
                                if isinstance(cfg, dict) and cfg.get("context_length"):
                                    loaded_ctx = int(cfg["context_length"])
                        raw_type = str(item.get("type", "llm")).lower()
                        models.append(
                            ModelInfo(
                                id=str(item.get("key") or item.get("id", "")),
                                display_name=str(item.get("display_name") or item.get("key", "")),
                                model_type="embedding" if "embed" in raw_type else raw_type,
                                architecture=str(item.get("architecture") or ""),
                                quantization=quant_name,
                                params_string=str(item.get("params_string") or ""),
                                size_bytes=int(item.get("size_bytes") or 0),
                                max_context_length=int(item.get("max_context_length") or 0),
                                loaded=len(instances) > 0,
                                loaded_context_length=loaded_ctx,
                                loaded_instance_ids=instance_ids,
                                tool_use=bool(caps.get("trained_for_tool_use", False)),
                                vision=bool(caps.get("vision", False)),
                                reasoning=bool(caps.get("reasoning", False)),
                                publisher=str(item.get("publisher") or ""),
                            )
                        )
                    if models:
                        self._last_models = models
                        return models
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("v1 models discovery unavailable: %s", exc)

        # 2) Fallback: LM Studio v0 REST API
        try:
            with self._http(timeout=6.0) as client:
                resp = client.get(f"{self.base_url}/api/v0/models")
                if resp.status_code == 200:
                    payload = resp.json()
                    for item in payload.get("data", []):
                        raw_type = str(item.get("type", "llm")).lower()
                        caps = item.get("capabilities") or []
                        models.append(
                            ModelInfo(
                                id=str(item.get("id", "")),
                                display_name=str(item.get("id", "")),
                                model_type="embedding" if "embed" in raw_type else raw_type,
                                architecture=str(item.get("arch") or ""),
                                quantization=str(item.get("quantization") or ""),
                                max_context_length=int(item.get("max_context_length") or 0),
                                loaded=str(item.get("state", "")).lower() == "loaded",
                                loaded_context_length=int(item.get("loaded_context_length") or 0),
                                tool_use="tool_use" in caps,
                                publisher=str(item.get("publisher") or ""),
                            )
                        )
                    if models:
                        self._last_models = models
                        return models
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("v0 models discovery unavailable: %s", exc)

        # 3) Basic OpenAI-compatible fallback
        try:
            with self._http(timeout=6.0) as client:
                resp = client.get(f"{self.base_url}/v1/models")
                resp.raise_for_status()
                payload = resp.json()
                for item in payload.get("data", []):
                    mid = str(item.get("id", ""))
                    is_emb = "embed" in mid.lower()
                    models.append(
                        ModelInfo(
                            id=mid,
                            display_name=mid,
                            model_type="embedding" if is_emb else "llm",
                        )
                    )
        except (httpx.HTTPError, ValueError) as exc:
            raise LMStudioError(
                f"Cannot reach LM Studio at {self.base_url}. "
                "Start LM Studio's local server on port 1235 and retry."
            ) from exc

        self._last_models = models
        return models

    def get_loaded_models(self) -> List[ModelInfo]:
        return [m for m in self.discover_models() if m.loaded]

    # ── Single-LLM Loading & Unloading ───────────────────────────────────────

    def unload_model(self, model: ModelInfo) -> bool:
        """Unload a loaded model instance using LM Studio REST API, falling back to lms CLI."""
        targets = model.loaded_instance_ids or [model.id]
        unloaded_any = False

        with self._http(timeout=30.0) as client:
            for target in targets:
                try:
                    resp = client.post(
                        f"{self.base_url}/api/v1/models/unload",
                        json={"instance_id": target},
                    )
                    if resp.status_code == 200:
                        unloaded_any = True
                        logger.info("Unloaded model instance via API: %s", target)
                except httpx.HTTPError as exc:
                    logger.debug("API unload failed for %s: %s", target, exc)

        if not unloaded_any and self._lms_cli:
            try:
                res = subprocess.run(
                    [self._lms_cli, "unload", model.id],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if res.returncode == 0:
                    unloaded_any = True
                    logger.info("Unloaded model via lms CLI: %s", model.id)
            except Exception as exc:
                logger.warning("lms unload failed for %s: %s", model.id, exc)

        return unloaded_any

    def load_model(
        self,
        model_id: str,
        context_length: Optional[int] = None,
        is_embedding: bool = False,
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> bool:
        """Load a model with the requested context length (default 4096)."""
        ctx = int(context_length or self.context_length)
        if is_embedding:
            ctx = min(ctx, 2048)

        if status_cb:
            status_cb(f"Loading {model_id} (ctx={ctx})...")

        payload: Dict[str, Any] = {"model": model_id}
        if not is_embedding:
            payload["context_length"] = ctx

        try:
            with self._http(timeout=float(self.load_timeout)) as client:
                resp = client.post(f"{self.base_url}/api/v1/models/load", json=payload)
                if resp.status_code == 200:
                    logger.info("Loaded model via API: %s (ctx=%d)", model_id, ctx)
                    return True
                logger.warning(
                    "API load returned HTTP %s for %s: %s",
                    resp.status_code,
                    model_id,
                    resp.text[:250],
                )
        except httpx.HTTPError as exc:
            logger.warning("API load failed for %s: %s", model_id, exc)

        if self._lms_cli:
            try:
                cmd = [self._lms_cli, "load", model_id, "-y"]
                if not is_embedding:
                    cmd += ["--context-length", str(ctx)]
                res = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.load_timeout,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if res.returncode == 0:
                    logger.info("Loaded model via lms CLI: %s (ctx=%d)", model_id, ctx)
                    return True
                logger.warning("lms load stderr: %s", res.stderr[:300])
            except Exception as exc:
                logger.warning("lms load failed for %s: %s", model_id, exc)

        return False

    def ensure_single_llm_loaded(
        self,
        target_model_id: str,
        single_llm_mode: bool = True,
        context_length: Optional[int] = None,
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> ModelInfo:
        """Guarantee target LLM is loaded and (in single-LLM mode) other large LLMs are unloaded."""
        with self._load_lock:
            models = self.discover_models()
            target = next((m for m in models if m.id == target_model_id), None)
            if not target:
                raise LMStudioError(
                    f"Model '{target_model_id}' is not installed in LM Studio."
                )

            if single_llm_mode and not target.is_embedding:
                for m in models:
                    if m.id != target.id and m.loaded and m.is_large_llm:
                        if status_cb:
                            status_cb(f"Unloading {m.short_label} to free VRAM...")
                        self.unload_model(m)

            if target.is_embedding:
                if not target.loaded:
                    ok = self.load_model(
                        target.id,
                        context_length=min(int(context_length or self.context_length), 2048),
                        is_embedding=True,
                        status_cb=status_cb,
                    )
                    if not ok:
                        logger.warning(
                            "Explicit load failed for embedding model %s; relying on LM Studio JIT load.",
                            target.id,
                        )
            else:
                ctx = int(context_length or self.context_length)
                needs_reload = (
                    target.loaded
                    and target.loaded_context_length > 0
                    and target.loaded_context_length < ctx
                )
                if needs_reload:
                    if status_cb:
                        status_cb(f"Reloading {target.short_label} at {ctx} tokens...")
                    self.unload_model(target)
                    target.loaded = False

                if not target.loaded:
                    ok = self.load_model(
                        target.id,
                        context_length=ctx,
                        is_embedding=False,
                        status_cb=status_cb,
                    )
                    if not ok:
                        raise LMStudioError(
                            f"Failed to load model '{target.id}' in LM Studio. "
                            "Check available RAM/VRAM (4GB RX 6500M / 8GB RAM)."
                        )

            # Refresh metadata so UI shows accurate live state
            refreshed = self.discover_models()
            return next((m for m in refreshed if m.id == target_model_id), target)

    # ── Chat Completion (Streaming & Non-Streaming) ──────────────────────────

    def stream_chat(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stop_event: Optional[threading.Event] = None,
        on_reasoning: Optional[Callable[[str], None]] = None,
    ) -> Generator[str, None, Dict[str, Any]]:
        """Stream real tokens from LM Studio /v1/chat/completions.

        Yields visible text deltas, forwards optional reasoning_content via on_reasoning,
        and returns summary stats (duration_ms, finish_reason, usage).
        """
        payload: Dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": True,
        }
        start = time.perf_counter()
        finish_reason = ""
        usage: Dict[str, Any] = {}
        chunk_count = 0
        reasoning_buffer: List[str] = []

        try:
            with self._http(timeout=float(self.request_timeout)) as client:
                with client.stream(
                    "POST",
                    f"{self.base_url}/v1/chat/completions",
                    json=payload,
                ) as resp:
                    if resp.status_code != 200:
                        body = resp.read().decode("utf-8", errors="replace")
                        raise LMStudioError(
                            f"LM Studio returned HTTP {resp.status_code}: {body[:300]}"
                        )
                    for line in resp.iter_lines():
                        if stop_event and stop_event.is_set():
                            finish_reason = "stopped"
                            break
                        if not line:
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                        except ValueError:
                            continue
                        if data.get("usage"):
                            usage = data["usage"]
                        choices = data.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        if choice.get("finish_reason"):
                            finish_reason = str(choice["finish_reason"])
                        delta = choice.get("delta") or {}
                        r_text = delta.get("reasoning_content") or ""
                        if r_text:
                            reasoning_buffer.append(r_text)
                            if on_reasoning:
                                on_reasoning(r_text)
                        text = delta.get("content") or ""
                        if text:
                            chunk_count += 1
                            yield text
        except httpx.HTTPError as exc:
            raise LMStudioError(f"Streaming error from LM Studio: {exc}") from exc

        # If a reasoning model stopped due to max_tokens before emitting final content,
        # surface a transparent note rather than an empty silent bubble.
        if chunk_count == 0 and reasoning_buffer and not (stop_event and stop_event.is_set()):
            yield (
                "_(Model spent its token budget reasoning before outputting a final answer. "
                "Increase **Max Response Tokens** in Settings or retry.)_"
            )

        duration_ms = int((time.perf_counter() - start) * 1000)
        return {
            "duration_ms": duration_ms,
            "finish_reason": finish_reason or "stop",
            "chunks": chunk_count,
            "reasoning_chars": sum(len(x) for x in reasoning_buffer),
            "usage": usage,
        }

    def chat_once(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Single non-streaming completion (used for tool selection & health verification)."""
        payload: Dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            if tool_choice:
                payload["tool_choice"] = tool_choice

        start = time.perf_counter()
        try:
            with self._http(timeout=float(self.request_timeout)) as client:
                resp = client.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=payload,
                )
                if resp.status_code != 200:
                    raise LMStudioError(
                        f"LM Studio returned HTTP {resp.status_code}: {resp.text[:300]}"
                    )
                data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise LMStudioError(f"Completion request failed: {exc}") from exc

        data["_aster_duration_ms"] = int((time.perf_counter() - start) * 1000)
        return data

    # ── Embeddings ───────────────────────────────────────────────────────────

    def embed(
        self,
        model_id: str,
        texts: List[str],
    ) -> List[List[float]]:
        """Generate real dense embeddings through LM Studio /v1/embeddings."""
        if not texts:
            return []
        payload = {"model": model_id, "input": texts}
        try:
            with self._http(timeout=float(self.request_timeout)) as client:
                resp = client.post(f"{self.base_url}/v1/embeddings", json=payload)
                if resp.status_code != 200:
                    raise LMStudioError(
                        f"Embedding API HTTP {resp.status_code}: {resp.text[:300]}"
                    )
                data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise LMStudioError(f"Embedding request failed: {exc}") from exc

        items = sorted(data.get("data", []), key=lambda x: x.get("index", 0))
        vectors = [item["embedding"] for item in items if "embedding" in item]
        if len(vectors) != len(texts):
            raise LMStudioError(
                f"Expected {len(texts)} embeddings from {model_id}, got {len(vectors)}."
            )
        return vectors

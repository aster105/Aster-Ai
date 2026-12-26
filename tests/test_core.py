"""Unit & component tests for ASTER AI (router, storage, shared context, security, memory math)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from aster_ai.config import PROJECT_ROOT, AppConfig
from aster_ai.llm_client import LMStudioError, ModelInfo, _ensure_localhost_only
from aster_ai.memory import SemanticMemory
from aster_ai.monitor import HardwareMonitor
from aster_ai.router import ModelRouter, resolve_role_map
from aster_ai.storage import Storage
from aster_ai.tools import ToolRegistry, resolve_safe_project_path, safe_eval_math


def _sample_models() -> list[ModelInfo]:
    return [
        ModelInfo(
            id="google/gemma-4-e2b",
            display_name="Gemma 4 E2B",
            model_type="llm",
            size_bytes=4_414_788_475,
            tool_use=True,
        ),
        ModelInfo(
            id="phi-4-mini-reasoning",
            display_name="Phi 4 Mini Reasoning",
            model_type="llm",
            size_bytes=3_155_626_427,
        ),
        ModelInfo(
            id="qwen2.5-coder-3b-instruct",
            display_name="Qwen2.5 Coder 3B Instruct",
            model_type="llm",
            size_bytes=1_929_903_072,
        ),
        ModelInfo(
            id="functiongemma-270m-it",
            display_name="Functiongemma 270m Instruct",
            model_type="llm",
            size_bytes=291_558_624,
            tool_use=True,
        ),
        ModelInfo(
            id="text-embedding-embeddinggemma-300m",
            display_name="Embeddinggemma 300M",
            model_type="embedding",
            size_bytes=333_590_944,
        ),
        ModelInfo(
            id="text-embedding-nomic-embed-text-v1.5",
            display_name="Nomic Embed Text v1.5",
            model_type="embedding",
            size_bytes=84_106_624,
        ),
    ]


def test_localhost_safety_policy() -> None:
    _ensure_localhost_only("http://localhost:1235")
    _ensure_localhost_only("http://127.0.0.1:1235")
    with pytest.raises(LMStudioError):
        _ensure_localhost_only("https://api.openai.com")


def test_model_router_all_roles() -> None:
    models = _sample_models()
    cfg = AppConfig()
    router = ModelRouter(cfg)

    rmap = resolve_role_map(models)
    assert rmap["primary"].id == "google/gemma-4-e2b"
    assert rmap["reasoning"].id == "phi-4-mini-reasoning"
    assert rmap["coding"].id == "qwen2.5-coder-3b-instruct"
    assert rmap["function"].id == "functiongemma-270m-it"
    assert rmap["embedding_primary"].id == "text-embedding-embeddinggemma-300m"
    assert rmap["embedding_alt"].id == "text-embedding-nomic-embed-text-v1.5"

    assert router.route("Summarize the history of Roman architecture.", models).model_id == "google/gemma-4-e2b"
    assert router.route("Write a Python function to reverse a linked list.", models).model_id == "qwen2.5-coder-3b-instruct"
    assert router.route("Solve the integral of x^2 from 0 to 3 and prove it.", models).model_id == "phi-4-mini-reasoning"
    assert router.route("What time is it right now?", models).model_id == "functiongemma-270m-it"


def test_manual_model_override() -> None:
    models = _sample_models()
    cfg = AppConfig(auto_route=False, manual_model_id="phi-4-mini-reasoning")
    router = ModelRouter(cfg)
    decision = router.route("Write a Python script", models)
    assert decision.model_id == "phi-4-mini-reasoning"
    assert decision.manual_override is True


def test_storage_and_shared_context_budget(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "test.db")
    try:
        conv = storage.create_conversation("Multi-model test")
        storage.add_message(conv.id, "user", "First message about neural nets.")
        storage.add_message(conv.id, "assistant", "Got it, neural nets.", model_id="google/gemma-4-e2b")
        storage.add_message(conv.id, "user", "Now write Python code for a perceptron.")
        storage.add_message(conv.id, "assistant", "def perceptron(): pass", model_id="qwen2.5-coder-3b-instruct")

        msgs, used = storage.build_shared_context(
            conv.id,
            system_prompt="You are ASTER.",
            context_limit=4096,
            response_reserve=768,
            memory_snippets=["User uses AMD RX 6500M 4GB VRAM."],
        )
        assert msgs[0]["role"] == "system"
        assert "AMD RX 6500M" in msgs[0]["content"]
        assert len(msgs) == 5
        assert used < 4096

        # Config roundtrip
        cfg = AppConfig(theme="ultron", context_length=4096, manual_model_id="qwen2.5-coder-3b-instruct")
        storage.save_config(cfg)
        loaded = storage.load_config()
        assert loaded.theme == "ultron"
        assert loaded.manual_model_id == "qwen2.5-coder-3b-instruct"
    finally:
        storage.close()


def test_safe_math_and_path_sandbox() -> None:
    assert safe_eval_math("(12 * 8) / 4 + 2**3") == 32.0
    with pytest.raises(Exception):
        safe_eval_math("__import__('os').system('echo pwned')")

    # Path inside project allowed
    ok_path = resolve_safe_project_path("workspace_notes/test.md")
    assert str(ok_path).startswith(str(PROJECT_ROOT.resolve()))

    # Traversal outside project blocked
    with pytest.raises(PermissionError):
        resolve_safe_project_path("../../Windows/System32/cmd.exe")


def test_tool_permission_enforcement(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "tools.db")
    monitor = MagicMock(spec=HardwareMonitor)
    mem = MagicMock(spec=SemanticMemory)
    registry = ToolRegistry(storage, monitor, mem)
    try:
        req = registry._build_request("create_note", {"filename": "secret.md", "content": "hi"})
        assert req is not None and req.requires_approval is True

        # Denied -> must NOT execute and must audit
        res_denied = registry.execute(req, "c1", approved=False)
        assert res_denied.success is False
        audits = storage.list_tool_audit(5)
        assert len(audits) == 1 and audits[0].status == "denied"

        # Unknown tool -> strictly blocked
        assert registry._build_request("run_shell", {"cmd": "dir"}) is None
    finally:
        storage.close()


def test_semantic_memory_cosine_search(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "mem.db")
    client = MagicMock()

    # Return deterministic unit vectors matching queries
    fake_vectors = {
        "rx 6500m gpu": [1.0, 0.0, 0.0],
        "favorite food": [0.0, 1.0, 0.0],
        "my graphics card": [0.95, 0.05, 0.0],
    }

    def fake_ensure(model_id, **kwargs):
        return ModelInfo(id=model_id, display_name=model_id, model_type="embedding", loaded=True)

    def fake_embed(model_id, texts):
        return [fake_vectors.get(t.lower(), [0.0, 0.0, 1.0]) for t in texts]

    client.ensure_single_llm_loaded.side_effect = fake_ensure
    client.embed.side_effect = fake_embed

    mem = SemanticMemory(storage, client)
    try:
        mem.add_memory("rx 6500m gpu", "text-embedding-embeddinggemma-300m", kind="fact")
        mem.add_memory("favorite food", "text-embedding-embeddinggemma-300m", kind="fact")
        hits = mem.search("my graphics card", "text-embedding-embeddinggemma-300m", top_k=2, min_score=0.5)
        assert len(hits) == 1
        assert hits[0].text == "rx 6500m gpu"
        assert np.isclose(hits[0].score, 0.95 / np.linalg.norm([0.95, 0.05, 0.0]), atol=1e-4)
    finally:
        storage.close()

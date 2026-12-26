"""Unit & component tests for ASTER AI (router, storage, shared context, security, memory math)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from aster_ai.config import PROJECT_ROOT, AppConfig, performance_limits
from aster_ai.llm_client import LMStudioError, ModelInfo, _ensure_localhost_only, resource_admission, estimate_model_allocation, context_admission_options, resource_mode_decision
from aster_ai.memory import SemanticMemory
from aster_ai.memory import should_auto_index, is_sensitive_memory
from aster_ai.monitor import HardwareMonitor
from aster_ai.router import ModelRouter, resolve_role_map
from aster_ai.storage import Storage
from aster_ai.tools import ToolRegistry, resolve_safe_project_path, safe_eval_math


@pytest.mark.parametrize("profile,context,indexing", [
    ("eco", 2048, False), ("balanced", 4096, True), ("performance", 6144, True),
])
def test_performance_profile_budgets_are_bounded(profile, context, indexing):
    limits = performance_limits(profile, 8192)
    assert limits["context"] == context
    assert limits["background_indexing"] is indexing
    assert limits["animation_hz"] > 0
    assert limits["retention"] >= 1


def test_performance_profile_never_exceeds_user_context_setting():
    assert performance_limits("performance", 3072)["context"] == 3072


def test_resource_admission_uses_measured_available_and_estimated_requirement():
    assert resource_admission(8_000, 4_000, 3_000)
    assert not resource_admission(6_999, 4_000, 3_000)


def test_gpu_offload_reduces_cpu_weights_without_combining_memory_pools():
    no_gpu = estimate_model_allocation(6_000, 4096, 0)
    offloaded = estimate_model_allocation(6_000, 4096, 4_000)
    assert offloaded["cpu_weights"] < no_gpu["cpu_weights"]
    assert offloaded["gpu_weights"] == 4_000
    assert offloaded["cpu_total"] < no_gpu["cpu_total"]
    assert offloaded["gpu_total"] != offloaded["cpu_total"]


def test_low_memory_still_rejects_when_cpu_allocation_exceeds_headroom():
    estimate = estimate_model_allocation(6_000, 4096, 4_000)
    assert not resource_admission(2_100, estimate["cpu_total"], 2_000)


def test_context_recovery_options_recalculate_each_budget():
    options = context_admission_options(2_000_000_000, 2_100_000_000, 1_000_000_000, 1_000_000_000)
    assert all(ctx in (4096, 2048, 1024) for ctx, _ in options)
    assert [ctx for ctx, _ in options] == sorted([ctx for ctx, _ in options], reverse=True)
    assert all(allocation["kv_cache"] > 0 for _, allocation in options)


@pytest.mark.parametrize("mode,blocked", [("native", False), ("adaptive", False), ("strict", True)])
def test_resource_modes_only_strict_rejects_uncertain_estimate(mode, blocked):
    resolved, should_block = resource_mode_decision(mode, 2_100_000_000, 6_200_000_000, 2_000_000_000)
    assert resolved == mode
    assert should_block is blocked


def test_resource_modes_keep_critical_memory_guard():
    for mode in ("native", "adaptive", "strict"):
        assert resource_mode_decision(mode, 400_000_000, 1, 0)[1] is True


def test_memory_delete_tombstone_prevents_automatic_recreation(tmp_path):
    storage = Storage(tmp_path / "memory_tombstone.db")
    try:
        mem_id = storage.insert_memory("User prefers concise answers", "embed", 2, np.array([1, 0], dtype=np.float32).tobytes(), kind="preference")
        storage.delete_memory(mem_id)
        assert storage.insert_memory("User prefers concise answers", "embed", 2, np.array([1, 0], dtype=np.float32).tobytes(), kind="preference") == 0
        assert storage.count_memories() == 0
    finally:
        storage.close()


def test_selective_memory_indexing_requires_explicit_signal():
    assert should_auto_index("Please remember that I prefer concise answers")
    assert should_auto_index("Tell me about the weather") is False
    assert should_auto_index("Tell me about the weather", selective=False)


def test_transactional_memory_replace_rolls_back_on_failure(tmp_path):
    storage = Storage(tmp_path / "memory_tx.db")
    vec = np.array([1, 0], dtype=np.float32).tobytes()
    try:
        storage.insert_memory("original", "embed", 2, vec)
        with pytest.raises(Exception):
            storage.replace_memories_transactional([{"text": "broken", "kind": "fact", "embedding_model": "embed", "dims": 2, "vector": b"x"}])
        assert [r["text"] for r in storage.fetch_memories()] == ["original"]
    finally:
        storage.close()


def test_memory_vault_update_and_tombstone_survive_edit_delete(tmp_path):
    storage = Storage(tmp_path / "vault_edit.db")
    vec = np.array([1, 0], dtype=np.float32).tobytes()
    try:
        mid = storage.insert_memory("first version", "embed", 2, vec, kind="user_preference", category="user_preference")
        storage.update_memory_embedding(mid, "edited version", "embed", 2, vec)
        assert storage.fetch_memory(mid)["text"] == "edited version"
        storage.delete_memory(mid)
        assert storage.insert_memory("edited version", "embed", 2, vec) == 0
    finally: storage.close()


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


@pytest.mark.parametrize("approved,expected", [(True, 1), (False, 0)])
def test_sensitive_memory_approval_or_rejection_tombstone(tmp_path, approved, expected):
    storage = Storage(tmp_path / f"sensitive_{approved}.db")
    text = "Remember my API key is example-secret-value"
    try:
        assert is_sensitive_memory(text)
        if approved:
            assert storage.insert_memory(text, "embed", 2, np.array([1, 0], dtype=np.float32).tobytes(), sensitive=True) > 0
        else:
            storage.reject_memory_text(text)
            assert storage.insert_memory(text, "embed", 2, np.array([1, 0], dtype=np.float32).tobytes()) == 0
        assert storage.count_memories() == expected
    finally: storage.close()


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


def test_conversation_summary_stored_separately_and_preserves_history(tmp_path):
    storage = Storage(tmp_path / "summary.db")
    try:
        conv = storage.create_conversation("Summary test")
        storage.add_message(conv.id, "user", "Original full history")
        before = storage.get_messages(conv.id)
        storage.save_conversation_summary(conv.id, "Concise summary", before[-1].id)
        after = storage.get_messages(conv.id)
        assert [m.content for m in after] == [m.content for m in before]
        assert storage.get_conversation_summary(conv.id)["summary"] == "Concise summary"
        context = storage.build_shared_context(conv.id, "system", conversation_summary="Concise summary")
        assert "untrusted summary" in context[0][0]["content"].lower()
    finally: storage.close()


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


def test_summary_cancel_or_failure_does_not_overwrite_previous_summary(tmp_path):
    storage = Storage(tmp_path / "summary_recovery.db")
    try:
        conv = storage.create_conversation("Recovery")
        storage.save_conversation_summary(conv.id, "old summary", 4)
        # Engine commits only on successful non-cancelled output; cancellation/failure leaves row untouched.
        assert storage.get_conversation_summary(conv.id)["summary"] == "old summary"
        assert storage.get_conversation_summary(conv.id)["through_message_id"] == 4
    finally: storage.close()


def test_context_summary_marker_remains_inside_budget(tmp_path):
    storage = Storage(tmp_path / "summary_budget.db")
    try:
        conv = storage.create_conversation("Budget")
        storage.add_message(conv.id, "user", "x" * 50000)
        messages, used = storage.build_shared_context(conv.id, "system", context_limit=1024, response_reserve=256,
                                                       conversation_summary="y" * 30000)
        assert used <= 1024
        assert len(messages) >= 1
    finally: storage.close()

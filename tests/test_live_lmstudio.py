"""Real live end-to-end verification against LM Studio at http://localhost:1235.

Tests:
1. Auto-discovery of installed models and role mapping
2. Single-LLM enforcement & context length=4096 load
3. Real streaming chat inference (Gemma 4 E2B)
4. Real embedding generation (EmbeddingGemma 300M) + semantic memory roundtrip
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aster_ai.config import AppConfig
from aster_ai.llm_client import LMStudioClient
from aster_ai.memory import SemanticMemory
from aster_ai.router import ModelRouter, resolve_role_map
from aster_ai.storage import Storage


def main() -> int:
    cfg = AppConfig()
    client = LMStudioClient(cfg.lm_studio_url, context_length=cfg.context_length)
    router = ModelRouter(cfg)

    print("1) Discovering models from LM Studio API...")
    models = client.discover_models()
    print(f"   Discovered {len(models)} models:")
    for m in models:
        kind = "EMB" if m.is_embedding else "LLM"
        print(f"   - [{kind}] {m.id} ({m.size_gb:.2f} GB, loaded={m.loaded})")

    rmap = resolve_role_map(models)
    print("\n2) Role mapping:")
    for role, model in rmap.items():
        print(f"   - {role}: {model.id if model else 'MISSING'}")

    primary = rmap.get("primary")
    if not primary:
        print("ERROR: Primary model not found!")
        return 1

    print(f"\n3) Testing single-LLM load & real streaming inference on {primary.id} (ctx=4096)...")
    loaded = client.ensure_single_llm_loaded(
        primary.id,
        single_llm_mode=True,
        context_length=4096,
        status_cb=lambda s: print(f"   [status] {s}"),
    )
    print(f"   Loaded: {loaded.id} (loaded={loaded.loaded}, ctx={loaded.loaded_context_length})")

    chunks = []
    reasoning_chars = 0
    gen = client.stream_chat(
        model_id=primary.id,
        messages=[
            {"role": "system", "content": "You are ASTER AI, a concise offline desktop assistant. Reply in one short sentence without extra persona."},
            {"role": "user", "content": "Confirm you are running locally as ASTER AI."},
        ],
        temperature=0.2,
        max_tokens=768,
        on_reasoning=lambda _: None,
    )
    for token in gen:
        chunks.append(token)
    reply = "".join(chunks).strip()
    print(f"   REAL STREAMED REPLY: {reply}")
    if not reply or "spent its token budget reasoning" in reply:
        print("ERROR: Model did not produce final answer within token budget!")
        return 1

    # Verify routing decision for code and math
    code_dec = router.route("Write a Python function to sort a list", models)
    math_dec = router.route("Solve x^2 - 5x + 6 = 0 step by step", models)
    fn_dec = router.route("What time is it right now?", models)
    print("\n4) Routing checks:")
    print(f"   - Code -> {code_dec.model_id}")
    print(f"   - Math -> {math_dec.model_id}")
    print(f"   - Tool -> {fn_dec.model_id}")

    # Test real embeddings & semantic memory roundtrip
    emb = router.resolve_embedding_model(models)
    if emb:
        print(f"\n5) Testing real embeddings via {emb.id}...")
        with tempfile.TemporaryDirectory() as td:
            storage = Storage(Path(td) / "live_mem.db")
            try:
                mem = SemanticMemory(storage, client)
                mem.add_memory(
                    "The user's laptop has a Ryzen 5 5600H CPU and Radeon RX 6500M 4GB GPU.",
                    emb.id,
                    kind="fact",
                    status_cb=lambda s: print(f"   [status] {s}"),
                )
                mem.add_memory(
                    "The user likes blue JARVIS and red Ultron desktop themes.",
                    emb.id,
                    kind="fact",
                )
                hits = mem.search("What graphics card does my laptop use?", emb.id, top_k=2, min_score=0.2)
                print(f"   Top semantic hit: ({hits[0].score:.3f}) {hits[0].text}" if hits else "   No hits!")
                assert hits and "RX 6500M" in hits[0].text
            finally:
                storage.close()
    else:
        print("   SKIP: No embedding model installed.")

    # Verify single large LLM constraint holds
    after = client.get_loaded_models()
    large_loaded = [m.id for m in after if m.is_large_llm]
    print(f"\n6) Currently loaded large LLMs: {large_loaded}")
    assert len(large_loaded) <= 1, f"Multiple large LLMs loaded: {large_loaded}"

    print("\nALL LIVE LM STUDIO CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

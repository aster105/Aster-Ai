from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from aster_ai.config import AppConfig
from aster_ai.llm_client import LMStudioClient, LMStudioError, ModelInfo, openai_reasoning_effort, resolve_reasoning_effort
from aster_ai.router import ModelRouter


class _Response:
    def __init__(self, status_code: int = 200, models: dict | None = None, lines: list[str] | None = None, body: bytes = b""):
        self.status_code = status_code
        self._models = models or {}
        self._lines = lines or []
        self._body = body

    def json(self):
        return self._models

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def iter_lines(self):
        return iter(self._lines)

    def read(self):
        return self._body


class _Client:
    def __init__(self, response: _Response, captured: list | None = None):
        self.response = response
        self.captured = captured if captured is not None else []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def get(self, _url):
        return self.response

    def stream(self, method, url, json):
        self.captured.append((method, url, json))
        return self.response


def test_capability_discovery_reads_allowed_options_and_default(monkeypatch):
    client = LMStudioClient()
    payload = {"models": [
        {"type": "llm", "key": "thinker", "capabilities": {"reasoning": {
            "allowed_options": ["on", "low", "medium"], "default": "medium"
        }}},
        {"type": "llm", "key": "plain", "capabilities": {"reasoning": False}},
    ]}
    monkeypatch.setattr(client, "_http", lambda **_kwargs: _Client(_Response(models=payload)))
    models = client.discover_models()
    assert models[0].reasoning_options == ["on", "low", "medium"]
    assert models[0].reasoning_default == "medium"
    assert models[1].reasoning_options == []
    assert models[1].reasoning is False


def test_unsupported_model_rejects_saved_off_but_auto_uses_model_default():
    model = ModelInfo("always-on", "Always On", "llm", reasoning_options=["on"], reasoning_default="on")
    assert resolve_reasoning_effort(model, "auto") is None
    assert resolve_reasoning_effort(model, "on") == "on"
    with pytest.raises(LMStudioError, match="does not support reasoning 'off'"):
        resolve_reasoning_effort(model, "off")
    plain = ModelInfo("plain", "Plain", "llm")
    with pytest.raises(LMStudioError, match="does not advertise native reasoning controls"):
        resolve_reasoning_effort(plain, "off")


def test_reasoning_preferences_persist_separately_per_model_and_interaction():
    cfg = AppConfig(
        reasoning_text_preferences={"model-a": "high", "model-b": "low"},
        reasoning_voice_preferences={"model-a": "off", "model-b": "auto"},
    )
    restored = AppConfig.from_dict(asdict(cfg))
    assert restored.reasoning_text_preferences == {"model-a": "high", "model-b": "low"}
    assert restored.reasoning_voice_preferences == {"model-a": "off", "model-b": "auto"}
    a = ModelInfo("model-a", "A", "llm", reasoning_options=["off", "high"])
    b = ModelInfo("model-b", "B", "llm", reasoning_options=["low", "medium"])
    assert resolve_reasoning_effort(a, restored.reasoning_text_preferences[a.id]) == "high"
    assert resolve_reasoning_effort(b, restored.reasoning_text_preferences[b.id]) == "low"
    assert resolve_reasoning_effort(a, restored.reasoning_voice_preferences[a.id], voice=True) == "off"


def test_model_switching_applies_the_preference_for_the_routed_model():
    first = ModelInfo("model-a", "A", "llm", reasoning_options=["off", "high"])
    second = ModelInfo("model-b", "B", "llm", reasoning_options=["on", "low"])
    config = AppConfig(
        auto_route=False,
        manual_model_id=first.id,
        reasoning_text_preferences={first.id: "high", second.id: "low"},
    )
    router = ModelRouter(config)
    decision = router.route("hello", [first, second])
    assert resolve_reasoning_effort(first, config.reasoning_text_preferences[decision.model_id]) == "high"
    config.manual_model_id = second.id
    decision = router.route("hello", [first, second])
    assert resolve_reasoning_effort(second, config.reasoning_text_preferences[decision.model_id]) == "low"


@pytest.mark.parametrize(("requested", "expected"), [("off", "none"), ("on", "medium"), ("low", "low")])
def test_chat_completions_uses_correct_reasoning_effort_and_separates_output(monkeypatch, requested, expected):
    captured = []
    lines = [
        "data: " + json.dumps({"choices": [{"delta": {"reasoning_content": "private reasoning"}}]}),
        "data: " + json.dumps({"choices": [{"delta": {"content": "final answer"}}]}),
        "data: [DONE]",
    ]
    client = LMStudioClient()
    monkeypatch.setattr(client, "_http", lambda **_kwargs: _Client(_Response(lines=lines), captured))
    reasoning = []
    output = list(client.stream_chat("model", [{"role": "user", "content": "hi"}],
                                    reasoning_effort=requested, on_reasoning=reasoning.append))
    assert "".join(output) == "final answer"
    assert reasoning == ["private reasoning"]
    spoken = []

    class FakeVoice:
        def speak_async(self, text):
            spoken.append(text)

    FakeVoice().speak_async("".join(output))
    assert spoken == ["final answer"]
    assert captured[0][1].endswith("/v1/chat/completions")
    assert captured[0][2]["reasoning_effort"] == expected


@pytest.mark.parametrize(
    ("capability", "effort"),
    [("off", "none"), ("on", "medium"), ("low", "low"), ("medium", "medium"), ("high", "high")],
)
def test_model_capability_to_openai_effort_mapping(capability, effort):
    assert openai_reasoning_effort(capability) == effort


def test_inline_think_markup_is_removed_from_final_stream_across_chunk_boundaries(monkeypatch):
    captured = []
    chunks = ["The answer. <thi", "nk>private thought", "<", "/think> Final answer."]
    lines = [
        "data: " + json.dumps({"choices": [{"delta": {"content": chunk}}]}) for chunk in chunks
    ] + ["data: [DONE]"]
    client = LMStudioClient()
    monkeypatch.setattr(client, "_http", lambda **_kwargs: _Client(_Response(lines=lines), captured))
    reasoning = []
    output = list(client.stream_chat("model", [], on_reasoning=reasoning.append))
    assert "".join(output).strip() == "The answer.  Final answer."
    assert "".join(reasoning) == "private thought"


def test_auto_omits_reasoning_parameter(monkeypatch):
    captured = []
    client = LMStudioClient()
    lines = ["data: [DONE]"]
    monkeypatch.setattr(client, "_http", lambda **_kwargs: _Client(_Response(lines=lines), captured))
    assert list(client.stream_chat("model", [], reasoning_effort=None)) == []
    assert "reasoning_effort" not in captured[0][2]


def test_rejected_reasoning_setting_is_not_retried_or_silently_ignored(monkeypatch):
    captured = []
    client = LMStudioClient()
    monkeypatch.setattr(client, "_http", lambda **_kwargs: _Client(
        _Response(status_code=400, body=b'{"error":"reasoning_effort unsupported"}'), captured
    ))
    with pytest.raises(LMStudioError, match="no fallback was sent"):
        list(client.stream_chat("model", [], reasoning_effort="high"))
    assert len(captured) == 1

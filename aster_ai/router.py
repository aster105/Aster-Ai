"""Automatic model router mapping user intent to installed LM Studio models."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from .config import ROLE_LABELS, ROLE_PATTERNS, AppConfig
from .llm_client import ModelInfo


@dataclass
class RouteDecision:
    """Explains which model was chosen and why."""

    model_id: str
    role: str
    role_label: str
    reason: str
    manual_override: bool = False


_CODE_PATTERNS = re.compile(
    r"\b("
    r"code|python|pyside|pyqt|qt|javascript|typescript|java|c\+\+|rust|golang|html|css|sql|"
    r"bash|powershell|script|function|class|method|bug|debug|traceback|exception|error|"
    r"refactor|regex|api|json|yaml|git|docker|algorithm|data structure|unit test|pytest|"
    r"compile|syntax|variable|loop|async|await|flask|fastapi|django|react|node"
    r")\b|```",
    re.IGNORECASE,
)

_MATH_REASONING_PATTERNS = re.compile(
    r"\b("
    r"solve|calculate|compute|equation|integral|derivative|matrix|algebra|calculus|"
    r"geometry|trigonometry|probability|statistics|variance|theorem|proof|prove|lemma|"
    r"logic|puzzle|riddle|deduce|syllogism|combinatorics|factorial|prime|polynomial|"
    r"differential|optimization|eigenvalue|series|limit|logarithm|percent|ratio|"
    r"step[- ]by[- ]step|reason through|think carefully"
    r")\b|[=+\-*/^]\s*\d|\d+\s*[+\-*/^]\s*\d",
    re.IGNORECASE,
)

_ACTION_TOOL_PATTERNS = re.compile(
    r"\b("
    r"what time|current time|today'?s date|system status|cpu usage|ram usage|gpu usage|"
    r"memory usage|hardware status|list files|show files|project files|read file|open file|"
    r"save note|create note|write file|make a note|remember that|remember this|"
    r"open notepad|open calculator|launch notepad|launch calculator|open project folder|"
    r"search memory|recall what"
    r")\b",
    re.IGNORECASE,
)


def match_model_for_role(
    role: str,
    models: List[ModelInfo],
    overrides: Optional[Dict[str, str]] = None,
) -> Optional[ModelInfo]:
    """Dynamically resolve a logical role to an actually installed LM Studio model."""
    if not models:
        return None

    overrides = overrides or {}
    override_id = (overrides.get(role) or "").strip()
    if override_id:
        exact = next((m for m in models if m.id == override_id), None)
        if exact:
            return exact

    is_emb_role = role.startswith("embedding")
    candidates = [m for m in models if m.is_embedding == is_emb_role]
    if not candidates:
        return None

    patterns = ROLE_PATTERNS.get(role, [])
    for pat in patterns:
        pat_low = pat.lower()
        # Prefer exact ID match first, then substring match.
        for m in candidates:
            if m.id.lower() == pat_low:
                return m
        for m in candidates:
            if pat_low in m.id.lower() or pat_low in m.display_name.lower():
                return m

    return None


def resolve_role_map(
    models: List[ModelInfo],
    overrides: Optional[Dict[str, str]] = None,
) -> Dict[str, Optional[ModelInfo]]:
    """Return current role -> ModelInfo mapping across all 6 configured roles."""
    return {
        role: match_model_for_role(role, models, overrides)
        for role in ROLE_PATTERNS.keys()
    }


class ModelRouter:
    """Routes prompts to the best local model while respecting manual overrides."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def update_config(self, config: AppConfig) -> None:
        self.config = config

    def detect_intent_role(self, prompt: str) -> tuple[str, str]:
        """Classify user prompt into (role_key, human_reason)."""
        text = prompt.strip()
        if not text:
            return "primary", "Empty prompt — defaulting to primary model"

        # 1) Explicit tool / system action requests -> FunctionGemma 270M
        if self.config.tools_enabled and _ACTION_TOOL_PATTERNS.search(text):
            return "function", "Detected local action/tool intent"

        code_hits = len(_CODE_PATTERNS.findall(text))
        math_hits = len(_MATH_REASONING_PATTERNS.findall(text))

        # Strong code signals (fenced block or multiple programming keywords)
        if "```" in text or code_hits >= 2 or (code_hits >= 1 and math_hits == 0):
            return "coding", "Detected programming / code task"

        # Strong math or formal reasoning signals
        if math_hits >= 1 and math_hits >= code_hits:
            return "reasoning", "Detected mathematics / reasoning task"

        return "primary", "General conversation & primary intelligence"

    def route(
        self,
        prompt: str,
        discovered_models: List[ModelInfo],
        force_role: Optional[str] = None,
    ) -> Optional[RouteDecision]:
        """Choose the best available model ID for the request."""
        llm_models = [m for m in discovered_models if not m.is_embedding]
        if not llm_models:
            return None

        # Manual model lock in Settings / Quick Selector
        if not self.config.auto_route and self.config.manual_model_id:
            locked = next(
                (m for m in llm_models if m.id == self.config.manual_model_id),
                None,
            )
            if locked:
                return RouteDecision(
                    model_id=locked.id,
                    role="manual",
                    role_label="Manual Selection",
                    reason="User-locked model override",
                    manual_override=True,
                )

        if force_role:
            role, reason = force_role, f"Forced role: {ROLE_LABELS.get(force_role, force_role)}"
        else:
            role, reason = self.detect_intent_role(prompt)

        target = match_model_for_role(role, discovered_models, self.config.role_overrides)

        # Graceful fallback to primary intelligence (Gemma 4 E2B), then first installed LLM
        if not target and role != "primary":
            fallback = match_model_for_role(
                "primary", discovered_models, self.config.role_overrides
            )
            if fallback:
                return RouteDecision(
                    model_id=fallback.id,
                    role="primary",
                    role_label=ROLE_LABELS["primary"],
                    reason=f"{reason} (role model unavailable — fell back to primary)",
                )

        if not target:
            target = llm_models[0]
            return RouteDecision(
                model_id=target.id,
                role="primary",
                role_label=ROLE_LABELS["primary"],
                reason=f"Fallback to installed model {target.id}",
            )

        return RouteDecision(
            model_id=target.id,
            role=role,
            role_label=ROLE_LABELS.get(role, role),
            reason=reason,
        )

    def resolve_embedding_model(
        self, discovered_models: List[ModelInfo]
    ) -> Optional[ModelInfo]:
        """Resolve configured embedding model (EmbeddingGemma 300M or Nomic v1.5)."""
        preferred_role = self.config.memory_embedding_role or "embedding_primary"
        model = match_model_for_role(
            preferred_role, discovered_models, self.config.role_overrides
        )
        if model:
            return model
        alt_role = (
            "embedding_alt"
            if preferred_role == "embedding_primary"
            else "embedding_primary"
        )
        model = match_model_for_role(
            alt_role, discovered_models, self.config.role_overrides
        )
        if model:
            return model
        return next((m for m in discovered_models if m.is_embedding), None)

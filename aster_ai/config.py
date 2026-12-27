"""Central configuration and safe path definitions for ASTER AI."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
NOTES_DIR: Path = PROJECT_ROOT / "workspace_notes"
DB_PATH: Path = DATA_DIR / "aster_ai.db"
LOG_PATH: Path = DATA_DIR / "aster_ai.log"

DEFAULT_LM_STUDIO_URL = "http://localhost:1235"
DEFAULT_CONTEXT_LENGTH = 4096
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 1024
SINGLE_LLM_MIN_SIZE_BYTES = 500_000_000  # ~500 MB threshold for "large" LLM slot

# Preferred patterns matched dynamically against models discovered via LM Studio API.
ROLE_PATTERNS: Dict[str, List[str]] = {
    "primary": ["google/gemma-4-e2b", "gemma-4-e2b", "gemma-4", "gemma"],
    "reasoning": ["phi-4-mini-reasoning", "phi-4", "reasoning", "deepseek-r1"],
    "coding": ["qwen2.5-coder-3b-instruct", "qwen2.5-coder", "coder", "codellama"],
    "function": ["functiongemma-270m-it", "functiongemma", "function"],
    "embedding_primary": [
        "text-embedding-embeddinggemma-300m",
        "embeddinggemma",
        "embedding-gemma",
    ],
    "embedding_alt": [
        "text-embedding-nomic-embed-text-v1.5",
        "nomic-embed",
        "nomic",
    ],
}

ROLE_LABELS: Dict[str, str] = {
    "primary": "Primary Intelligence",
    "reasoning": "Math & Reasoning",
    "coding": "Programming",
    "function": "Function Calling",
    "embedding_primary": "Semantic Memory",
    "embedding_alt": "Alt Embeddings",
}

DEFAULT_SYSTEM_PROMPT = (
    "You are ASTER AI, a sharp, calm, concise offline desktop AI assistant "
    "inspired by JARVIS. You run locally on the user's machine. Be accurate, "
    "practical, and direct. Never claim to have executed system actions unless "
    "a tool result explicitly confirms it."
)

# Strictly allowlisted apps that can be opened ONLY after explicit user confirmation.
APPROVED_APPS: Dict[str, List[str]] = {
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "explorer_project": ["explorer.exe", str(PROJECT_ROOT)],
}


@dataclass
class AppConfig:
    """User-editable persistent settings."""

    lm_studio_url: str = DEFAULT_LM_STUDIO_URL
    theme: str = "jarvis"  # aster | jarvis | ultron | matrix
    custom_accent_color: str = ""
    core_glow_intensity: float = 1.0
    interface_corner_radius: int = 10
    interface_mode: str = "standard"  # standard | compact | immersive
    immersive_telemetry_expanded: bool = False
    context_length: int = DEFAULT_CONTEXT_LENGTH
    max_response_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    auto_route: bool = True
    manual_model_id: str = ""
    single_llm_mode: bool = True
    performance_profile: str = "balanced"  # eco | balanced | performance
    ram_headroom_gb: float = 2.0
    resource_management_mode: str = "adaptive"  # native | adaptive | strict
    resource_management_mode: str = "adaptive"  # native | adaptive | strict
    thermal_warning_c: float = 85.0
    model_retention_count: int = 1
    auto_load_models: bool = True
    load_timeout_seconds: int = 120
    request_timeout_seconds: int = 180
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    # Optional explicit overrides per role (empty = auto-match from discovered models)
    role_overrides: Dict[str, str] = field(default_factory=dict)

    # Semantic memory settings
    memory_enabled: bool = True
    memory_top_k: int = 4
    memory_min_score: float = 0.35
    memory_embedding_role: str = "embedding_primary"  # or "embedding_alt"
    memory_auto_index: bool = True
    memory_selective_index: bool = True
    conversation_auto_summarize: bool = True
    conversation_summary_trigger_ratio: float = 0.78
    animation_fps: int = 30
    particle_count: int = 180
    particle_size: float = 2.0
    particle_glow: bool = True
    particle_rotation_speed: float = 24.0
    animation_transition_ms: int = 500
    animation_reduced_motion: bool = False
    audio_reactivity_enabled: bool = True
    microphone_sensitivity: int = 50
    audio_animation_intensity: float = 1.0
    audio_smoothing_ms: int = 120
    unload_embedding_after_use: bool = False

    # Safe tool / function-calling settings
    tools_enabled: bool = True
    allow_external_paths_with_approval: bool = True

    # Voice settings
    tts_enabled: bool = False
    tts_rate: int = 1  # Windows SAPI rate: -10..10 (1 is slightly crisp)
    tts_volume: int = 90  # 0..100
    stt_model_size: str = "tiny"  # Whisper Tiny keeps CPU/RAM use low on 8GB systems
    stt_input_device: str = ""  # Empty selects the Windows default input device
    stt_vad_enabled: bool = True
    stt_model_paths: Dict[str, str] = field(default_factory=dict)  # Optional imported Tiny/Base model folders

    # Per-model native reasoning preferences. Values are Auto/off/on/low/medium/high.
    reasoning_text_preferences: Dict[str, str] = field(default_factory=dict)
    reasoning_voice_preferences: Dict[str, str] = field(default_factory=dict)

    def normalized_base_url(self) -> str:
        url = (self.lm_studio_url or DEFAULT_LM_STUDIO_URL).strip().rstrip("/")
        if url.endswith("/v1"):
            url = url[:-3].rstrip("/")
        return url

    def openai_base_url(self) -> str:
        return f"{self.normalized_base_url()}/v1"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "AppConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def ensure_directories() -> None:
    """Create project-local runtime folders only."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def estimate_tokens(text: str) -> int:
    """Conservative offline token estimator tuned for 4096-token budget safety."""
    if not text:
        return 0
    # ~3.6 chars/token handles code, punctuation, and markdown safely.
    return max(1, int(len(text) / 3.6) + 1)


def performance_limits(profile: str, configured_context: int) -> dict:
    """Conservative operational budgets; these are policy values, not benchmarks."""
    key = (profile or "balanced").lower()
    values = {
        "eco": (2048, 0, 30, 1),
        "balanced": (4096, 1, 20, 2),
        "performance": (6144, 2, 15, 2),
    }
    context_cap, indexing, animation_hz, retention = values.get(key, values["balanced"])
    return {
        "context": max(512, min(int(configured_context), context_cap)),
        "background_indexing": bool(indexing),
        "animation_hz": animation_hz,
        "retention": retention,
    }

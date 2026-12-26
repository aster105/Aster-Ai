"""Approved safe function calling with strict sandboxing and explicit user permission."""

from __future__ import annotations

import ast
import json
import logging
import operator
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .config import APPROVED_APPS, NOTES_DIR, PROJECT_ROOT, ensure_directories
from .llm_client import LMStudioClient
from .memory import SemanticMemory
from .monitor import HardwareMonitor
from .storage import Storage

logger = logging.getLogger(__name__)


@dataclass
class ToolCallRequest:
    """Validated tool call awaiting explicit user permission (when required)."""

    tool_name: str
    arguments: Dict[str, Any]
    description: str
    risk_level: str  # "LOW" | "MEDIUM" | "HIGH"
    requires_approval: bool
    target_path: str = ""
    raw_model_output: str = ""


@dataclass
class ToolResult:
    tool_name: str
    success: bool
    output: str
    approved: bool


# Strict allowlist of OpenAI-compatible tool definitions for FunctionGemma 270M.
TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Return the current local date and time.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_status",
            "description": "Return live CPU, RAM, GPU, and VRAM telemetry.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_math",
            "description": "Safely evaluate a basic arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression, e.g. (12 * 8) / 4"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_project_files",
            "description": "List files inside the ASTER AI project folder (or a safe subfolder).",
            "parameters": {
                "type": "object",
                "properties": {
                    "subfolder": {"type": "string", "description": "Relative path inside project folder"}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_project_file",
            "description": "Read a text file located strictly inside the ASTER AI project folder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "relative_path": {"type": "string", "description": "Relative path inside project folder"}
                },
                "required": ["relative_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_note",
            "description": "Save a markdown note inside workspace_notes/. Requires explicit user approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "File name such as ideas.md"},
                    "content": {"type": "string", "description": "Note text content"},
                },
                "required": ["filename", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_project_file",
            "description": "Write or update a text file inside the project folder. Requires explicit user approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "relative_path": {"type": "string", "description": "Relative file path"},
                    "content": {"type": "string", "description": "File contents"},
                },
                "required": ["relative_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember_fact",
            "description": "Store a concise fact in persistent local semantic memory. Requires user approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string", "description": "Fact to remember"},
                },
                "required": ["fact"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_memory",
            "description": "Search local semantic memory for past notes and facts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_approved_app",
            "description": "Launch an allowlisted local app (notepad, calculator, explorer_project). Requires explicit user approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "app_key": {
                        "type": "string",
                        "enum": list(APPROVED_APPS.keys()),
                        "description": "Approved app identifier",
                    }
                },
                "required": ["app_key"],
            },
        },
    },
]

_TOOL_META: Dict[str, tuple[str, bool, str]] = {
    # tool_name: (risk_level, requires_approval, human_description)
    "get_current_time": ("LOW", False, "Read local system date and time"),
    "get_system_status": ("LOW", False, "Read live CPU, RAM, and GPU telemetry"),
    "calculate_math": ("LOW", False, "Evaluate arithmetic expression safely via AST"),
    "list_project_files": ("LOW", False, "List files inside the ASTER AI project folder"),
    "read_project_file": ("LOW", False, "Read a text file inside the ASTER AI project folder"),
    "search_memory": ("LOW", False, "Query persistent local semantic memory"),
    "create_note": ("MEDIUM", True, "Create/overwrite a note file inside workspace_notes/"),
    "write_project_file": ("HIGH", True, "Write or overwrite a file inside the project folder"),
    "remember_fact": ("MEDIUM", True, "Persist a new entry into semantic memory"),
    "open_approved_app": ("MEDIUM", True, "Launch an allowlisted Windows desktop application"),
}

_SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_eval_math(expression: str) -> float:
    """Evaluate arithmetic strictly with AST allowlist (never eval)."""
    node = ast.parse(expression.strip(), mode="eval").body

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_BIN_OPS:
            left = _eval(n.left)
            right = _eval(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large.")
            return float(_SAFE_BIN_OPS[type(n.op)](left, right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_UNARY_OPS:
            return float(_SAFE_UNARY_OPS[type(n.op)](_eval(n.operand)))
        raise ValueError("Only basic arithmetic operations are permitted.")

    return _eval(node)


def resolve_safe_project_path(raw_relative: str, base_dir: Path = PROJECT_ROOT) -> Path:
    """Resolve a path and strictly prevent escaping base_dir via '..' or absolute paths."""
    if not raw_relative or not raw_relative.strip():
        return base_dir.resolve()
    candidate = Path(raw_relative.strip())
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (base_dir / candidate).resolve()
    base_resolved = base_dir.resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise PermissionError(
            f"Access blocked: '{raw_relative}' resolves outside {base_resolved}."
        ) from exc
    return resolved


class ToolRegistry:
    """Proposes, validates, permission-gates, and executes safe allowlisted tools."""

    def __init__(
        self,
        storage: Storage,
        monitor: HardwareMonitor,
        memory: SemanticMemory,
    ) -> None:
        self.storage = storage
        self.monitor = monitor
        self.memory = memory

    def propose_tool_call(
        self,
        client: LMStudioClient,
        function_model_id: str,
        user_prompt: str,
    ) -> Optional[ToolCallRequest]:
        """Ask FunctionGemma 270M (with safe schema) to select an approved tool call."""
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a strict function-calling router. If the user's request matches "
                    "one of the approved tools, call it with accurate JSON arguments. "
                    "Do NOT invent tools. Never request unrestricted shell commands."
                ),
            },
            {"role": "user", "content": user_prompt},
        ]
        raw_text = ""
        try:
            resp = client.chat_once(
                model_id=function_model_id,
                messages=messages,
                temperature=0.0,
                max_tokens=256,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
            )
            choices = resp.get("choices") or []
            if choices:
                message = choices[0].get("message") or {}
                tool_calls = message.get("tool_calls") or []
                raw_text = message.get("content") or ""
                if tool_calls:
                    fn = (tool_calls[0] or {}).get("function") or {}
                    name = str(fn.get("name") or "").strip()
                    args_raw = fn.get("arguments") or "{}"
                    args = json.loads(args_raw) if isinstance(args_raw, str) else dict(args_raw)
                    return self._build_request(name, args, raw_text)

                # Fallback parse if model emitted JSON object directly in content
                parsed = self._parse_json_tool_call(raw_text)
                if parsed:
                    return self._build_request(parsed[0], parsed[1], raw_text)
        except Exception as exc:
            logger.warning("Function model call failed (%s); falling back to rule parser.", exc)

        # Deterministic safe fallback for crystal-clear local intents (still permission-gated!)
        return self._deterministic_intent_fallback(user_prompt, raw_text)

    @staticmethod
    def _parse_json_tool_call(text: str) -> Optional[tuple[str, Dict[str, Any]]]:
        if not text:
            return None
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
        except ValueError:
            return None
        name = obj.get("name") or obj.get("tool") or obj.get("function")
        args = obj.get("arguments") or obj.get("parameters") or obj.get("args") or {}
        if isinstance(name, str) and name in _TOOL_META and isinstance(args, dict):
            return name, args
        return None

    def _deterministic_intent_fallback(
        self, prompt: str, raw_text: str = ""
    ) -> Optional[ToolCallRequest]:
        low = prompt.strip().lower()
        if any(k in low for k in ("what time", "current time", "today's date", "todays date")):
            return self._build_request("get_current_time", {}, raw_text)
        if any(
            k in low
            for k in ("system status", "cpu usage", "ram usage", "gpu usage", "hardware status")
        ):
            return self._build_request("get_system_status", {}, raw_text)
        if any(k in low for k in ("list files", "show files", "project files")):
            return self._build_request("list_project_files", {}, raw_text)
        if "open notepad" in low or "launch notepad" in low:
            return self._build_request("open_approved_app", {"app_key": "notepad"}, raw_text)
        if "open calculator" in low or "launch calculator" in low:
            return self._build_request("open_approved_app", {"app_key": "calculator"}, raw_text)
        if "open project folder" in low:
            return self._build_request(
                "open_approved_app", {"app_key": "explorer_project"}, raw_text
            )
        m_rem = re.search(r"remember\s+(?:that|this)[:\s]+(.+)", prompt, re.IGNORECASE)
        if m_rem:
            return self._build_request(
                "remember_fact", {"fact": m_rem.group(1).strip()}, raw_text
            )
        return None

    def _build_request(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        raw_output: str = "",
    ) -> Optional[ToolCallRequest]:
        if tool_name not in _TOOL_META:
            logger.warning("Blocked unknown/unapproved tool: %s", tool_name)
            return None
        risk, req_approval, desc = _TOOL_META[tool_name]
        target_path = ""
        if tool_name == "create_note":
            fname = Path(str(arguments.get("filename", "note.md"))).name
            target_path = str((NOTES_DIR / fname).resolve())
        elif tool_name in ("write_project_file", "read_project_file"):
            rel = str(arguments.get("relative_path", ""))
            try:
                target_path = str(resolve_safe_project_path(rel))
            except PermissionError:
                target_path = f"BLOCKED OUTSIDE PROJECT: {rel}"
                risk = "HIGH"
                req_approval = True
        return ToolCallRequest(
            tool_name=tool_name,
            arguments=arguments,
            description=desc,
            risk_level=risk,
            requires_approval=req_approval,
            target_path=target_path,
            raw_model_output=raw_output,
        )

    def execute(
        self,
        request: ToolCallRequest,
        conversation_id: str,
        approved: bool,
        embedding_model_id: Optional[str] = None,
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> ToolResult:
        """Execute a validated tool call ONLY if approved (or strictly read-only)."""
        if request.requires_approval and not approved:
            msg = f"Action '{request.tool_name}' denied by user. No changes were made."
            self.storage.log_tool_action(
                conversation_id,
                request.tool_name,
                request.arguments,
                approved=False,
                status="denied",
                result_preview=msg,
            )
            return ToolResult(request.tool_name, False, msg, approved=False)

        try:
            output = self._dispatch(request, conversation_id, embedding_model_id, status_cb)
            self.storage.log_tool_action(
                conversation_id,
                request.tool_name,
                request.arguments,
                approved=approved or not request.requires_approval,
                status="ok",
                result_preview=output,
            )
            return ToolResult(
                request.tool_name,
                True,
                output,
                approved=approved or not request.requires_approval,
            )
        except Exception as exc:
            err = f"Tool error ({request.tool_name}): {exc}"
            self.storage.log_tool_action(
                conversation_id,
                request.tool_name,
                request.arguments,
                approved=approved,
                status="error",
                result_preview=err,
            )
            return ToolResult(request.tool_name, False, err, approved=approved)

    def _dispatch(
        self,
        req: ToolCallRequest,
        conversation_id: str,
        embedding_model_id: Optional[str],
        status_cb: Optional[Callable[[str], None]],
    ) -> str:
        name = req.tool_name
        args = req.arguments

        if name == "get_current_time":
            return datetime.now().strftime("%A, %B %d, %Y at %I:%M:%S %p")

        if name == "get_system_status":
            s = self.monitor.snapshot()
            gpu_txt = f"{s.gpu_percent:.1f}%" if s.gpu_percent is not None else "N/A"
            vram_txt = (
                f"{s.vram_used_mb:.0f} MB / {s.vram_total_mb:.0f} MB"
                if s.vram_used_mb is not None and s.vram_total_mb is not None
                else "N/A"
            )
            return (
                f"CPU ({s.cpu_name}): {s.cpu_percent:.1f}%\n"
                f"RAM: {s.ram_used_gb:.2f} GB / {s.ram_total_gb:.2f} GB ({s.ram_percent:.1f}%)\n"
                f"GPU ({s.gpu_name}): {gpu_txt} | VRAM: {vram_txt}"
            )

        if name == "calculate_math":
            expr = str(args.get("expression", "")).strip()
            val = safe_eval_math(expr)
            return f"{expr} = {val:g}"

        if name == "list_project_files":
            sub = str(args.get("subfolder", "")).strip()
            target = resolve_safe_project_path(sub)
            if not target.exists():
                return f"Folder does not exist: {target.relative_to(PROJECT_ROOT)}"
            entries = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
            lines = []
            for p in entries[:60]:
                tag = "[DIR]" if p.is_dir() else f"{p.stat().st_size} B"
                lines.append(f"- {p.relative_to(PROJECT_ROOT)}  ({tag})")
            return "\n".join(lines) if lines else "(empty folder)"

        if name == "read_project_file":
            rel = str(args.get("relative_path", "")).strip()
            target = resolve_safe_project_path(rel)
            if not target.exists() or not target.is_file():
                raise FileNotFoundError(f"File not found inside project: {rel}")
            text = target.read_text(encoding="utf-8", errors="replace")
            return text[:4000] + ("\n...[truncated]" if len(text) > 4000 else "")

        if name == "create_note":
            ensure_directories()
            raw_name = Path(str(args.get("filename", "note.md"))).name
            safe_name = re.sub(r"[^a-zA-Z0-9._\- ]", "_", raw_name).strip() or "note.md"
            if not safe_name.endswith((".md", ".txt")):
                safe_name += ".md"
            target = resolve_safe_project_path(safe_name, base_dir=NOTES_DIR)
            content = str(args.get("content", ""))
            target.write_text(content, encoding="utf-8")
            return f"Saved note to {target.relative_to(PROJECT_ROOT)} ({len(content)} chars)."

        if name == "write_project_file":
            rel = str(args.get("relative_path", "")).strip()
            if not rel:
                raise ValueError("Missing relative_path.")
            target = resolve_safe_project_path(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            content = str(args.get("content", ""))
            target.write_text(content, encoding="utf-8")
            return f"Wrote {len(content)} chars to {target.relative_to(PROJECT_ROOT)}."

        if name == "remember_fact":
            fact = str(args.get("fact", "")).strip()
            if not fact:
                raise ValueError("Empty fact cannot be remembered.")
            if not embedding_model_id:
                raise RuntimeError("No embedding model is available for semantic memory.")
            mid = self.memory.add_memory(
                text=fact,
                embedding_model_id=embedding_model_id,
                kind="fact",
                source_conversation_id=conversation_id,
                status_cb=status_cb,
            )
            return f"Stored semantic memory #{mid}: {fact}"

        if name == "search_memory":
            query = str(args.get("query", "")).strip()
            if not embedding_model_id:
                raise RuntimeError("No embedding model is available for semantic memory.")
            hits = self.memory.search(
                query=query,
                embedding_model_id=embedding_model_id,
                top_k=5,
                min_score=0.25,
                status_cb=status_cb,
            )
            if not hits:
                return "No matching memories found."
            return "\n".join(
                f"- ({h.score:.2f}) [{h.kind}] {h.text}" for h in hits
            )

        if name == "open_approved_app":
            key = str(args.get("app_key", "")).strip().lower()
            if key not in APPROVED_APPS:
                raise PermissionError(f"Application '{key}' is not on the approved allowlist.")
            cmd = APPROVED_APPS[key]
            subprocess.Popen(cmd, close_fds=True)
            return f"Launched approved application: {key}"

        raise ValueError(f"Unhandled tool: {name}")

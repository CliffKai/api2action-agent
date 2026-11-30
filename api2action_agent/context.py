"""Working memory (TaskState), wire-level denoising, and history compaction for API2Action."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

# Fields that are useful for offline telemetry/debugging but noisy or redundant for VLM control.
_NOISY_STATE_KEYS = frozenset({"joint_deg", "joints_deg", "workspace_mm"})
_NOISY_OK_RESULT_KEYS = frozenset({
    "before",
    "tool",
    "args",
    "command_sent",
    "joint_target_deg",
    "target_xyz_mm",
    "opening_target_mm",
    "target_mm",
    "position_error_mm",
    "clamp_force_n",
    "effort_nm",
})


def _round_vec(values: list[Any], ndigits: int = 1) -> list[Any]:
    out = []
    for v in values:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            r = round(float(v), ndigits)
            out.append(0.0 if r == 0.0 else r)
        else:
            out.append(v)
    return out


def sanitize_state(state: dict[str, Any] | None, *, include_joints: bool = False) -> dict[str, Any]:
    """Return a high-signal, model-facing view of robot state without noisy telemetry."""
    if not isinstance(state, dict) or not state:
        return {}
    clean: dict[str, Any] = {}
    for k, v in state.items():
        if not include_joints and k in _NOISY_STATE_KEYS:
            continue
        if k == "xyz_mm_rpy_deg" and isinstance(v, list) and len(v) >= 3:
            # Drop Euler RPY (gimbal-lock / ±180° wrap noise) and 16-digit float tails.
            clean["xyz_mm"] = _round_vec(v[:3], 1)
            continue
        if k in ("joint_deg", "joints_deg") and isinstance(v, list):
            clean["joint_deg"] = _round_vec(v, 1)
            continue
        if k == "opening_mm" and isinstance(v, (int, float)) and not isinstance(v, bool):
            clean[k] = round(float(v), 1)
            continue
        clean[k] = v
    return clean


def sanitize_tool_status(name: str, status: dict[str, Any]) -> dict[str, Any]:
    """Strip redundant/distracting fields from tool results before sending to the model."""
    if not isinstance(status, dict):
        return status
    ok = bool(status.get("ok"))
    data = status.get("data")
    if not isinstance(data, dict) or not data:
        return status
    if status.get("skipped") or data.get("compacted"):
        return status

    # Keep full diagnostic context on errors or explicit read-only state() inspection.
    if not ok or name == "state":
        clean_data = dict(data)
        if isinstance(clean_data.get("before"), dict):
            clean_data["before"] = sanitize_state(clean_data["before"], include_joints=True)
        if isinstance(clean_data.get("after"), dict):
            clean_data["after"] = sanitize_state(clean_data["after"], include_joints=True)
        if not ok:
            clean_data.pop("before", None)
        return {**status, "data": clean_data}

    # For successful motion/grip tools, flatten essential post-action state and drop telemetry bloat.
    clean_data: dict[str, Any] = {}
    after = data.get("after")
    if isinstance(after, dict):
        clean_data.update(sanitize_state(after, include_joints=False))
    for k, v in data.items():
        if k in _NOISY_OK_RESULT_KEYS or k == "after":
            continue
        if k == "delta_xyz_mm_rpy_deg" and isinstance(v, list) and len(v) >= 3:
            clean_data["delta_mm"] = _round_vec(v[:3], 1)
            continue
        if k == "opening_mm" and isinstance(v, (int, float)) and not isinstance(v, bool):
            clean_data[k] = round(float(v), 1)
            continue
        clean_data[k] = v
    return {**status, "data": clean_data}


def _strip_reasoning_from_replay(replay: Any) -> Any:
    """Remove stale reasoning/thinking traces from older assistant turns to prevent anchoring."""
    if not isinstance(replay, dict):
        return replay
    # OpenAI-compatible reasoning models (e.g. deepseek-flash)
    if "reasoning_content" in replay:
        return {k: v for k, v in replay.items() if k != "reasoning_content"}
    # Gemini thinking parts
    parts = replay.get("parts")
    if isinstance(parts, list) and any(isinstance(p, dict) and p.get("thought") for p in parts):
        kept = [p for p in parts if not (isinstance(p, dict) and p.get("thought"))]
        if kept:
            return {**replay, "parts": kept}
    return replay


@dataclass
class TaskState:
    instruction: str = ""
    steps: int = 0
    max_steps: int = 30
    blind_actions: int = 0
    max_blind_actions: int = 2
    last_obs_id: int = 0
    last_state: dict[str, Any] = field(default_factory=dict)
    last_stalled: bool | None = None
    last_grasped: bool | None = None

    def start_instruction(self, instruction: str, max_steps: int, max_blind_actions: int) -> None:
        self.instruction = instruction
        self.steps = 0
        self.max_steps = max_steps
        self.max_blind_actions = max_blind_actions

    def update_observation(self, state: dict[str, Any] | None, obs_id: int | None) -> None:
        if isinstance(state, dict) and state:
            self.last_state = dict(state)
        if obs_id is not None:
            self.last_obs_id = obs_id

    def update_tool_result(self, status: dict[str, Any], obs_id: int | None) -> None:
        if obs_id is not None:
            self.last_obs_id = obs_id
        data = status.get("data")
        if isinstance(data, dict):
            after = data.get("after")
            if isinstance(after, dict):
                self.last_state = dict(after)
            elif isinstance(data.get("before"), dict) and not self.last_state:
                self.last_state = dict(data["before"])
            if isinstance(data.get("grasped"), bool):
                self.last_grasped = data["grasped"]
            elif "stalled" in data:
                self.last_grasped = None
            if "stalled" in data:
                self.last_stalled = bool(data["stalled"])

    def render_header(self) -> str:
        parts = [
            f"step={self.steps}/{self.max_steps}",
            f"blind_actions={self.blind_actions}/{self.max_blind_actions}",
            f"last_obs=obs_{self.last_obs_id}" if self.last_obs_id else "last_obs=none",
        ]
        if self.last_grasped is not None:
            parts.append(f"last_grasped={str(self.last_grasped).lower()}")
        if self.last_stalled is not None:
            parts.append(f"last_grip_stalled={str(self.last_stalled).lower()}")
        if self.last_state:
            xyz = self.last_state.get("xyz_mm") or self.last_state.get("xyz_mm_rpy_deg")
            opening = self.last_state.get("opening_mm")
            if isinstance(xyz, list) and len(xyz) >= 3:
                coords = ",".join(f"{v:.1f}" for v in xyz[:3])
                parts.append(f"xyz_mm=[{coords}]")
            if isinstance(opening, (int, float)):
                parts.append(f"opening_mm={opening:.1f}")
            if self.last_state.get("at_home"):
                parts.append("at_home=true(call preset(center) first)")
            margin_warn = self.last_state.get("joint_margin_warn")
            if isinstance(margin_warn, str) and margin_warn:
                parts.append(f"margin_warn={margin_warn}")
            boundary_warn = self.last_state.get("boundary_warn")
            if isinstance(boundary_warn, str) and boundary_warn:
                parts.append(f"boundary_warn={boundary_warn}")
        return "[TaskState] " + " | ".join(parts)


def _summarize_tool_status(name: str, status: dict[str, Any]) -> dict[str, Any]:
    if not status.get("ok") or status.get("skipped"):
        return status
    data = status.get("data")
    if not isinstance(data, dict) or not data:
        return status
    summary: dict[str, Any] = {"compacted": True}
    if "delta_xyz_mm_rpy_deg" in data:
        summary["delta_xyz_mm"] = _round_vec(data["delta_xyz_mm_rpy_deg"][:3], 1)
    elif "delta_mm" in data:
        summary["delta_xyz_mm"] = _round_vec(data["delta_mm"][:3], 1)
    if "opening_mm" in data:
        summary["opening_mm"] = round(float(data["opening_mm"]), 1) if isinstance(data["opening_mm"], (int, float)) else data["opening_mm"]
    if "grasped" in data:
        summary["grasped"] = data["grasped"]
    if "stalled" in data:
        summary["stalled"] = data["stalled"]
    after = data.get("after")
    if isinstance(after, dict) and "opening_mm" in after and "opening_mm" not in summary:
        summary["opening_mm"] = round(float(after["opening_mm"]), 1) if isinstance(after["opening_mm"], (int, float)) else after["opening_mm"]
    return {"ok": True, "data": summary}


def compact_history(
    history: list[dict[str, Any]],
    *,
    checkpoint_tools: set[str] | frozenset[str] = frozenset(),
    max_full_turns: int = 8,
    keep_recent: int = 4,
) -> list[dict[str, Any]]:
    """Return a wire-protocol-safe compacted view of history without mutating the original."""
    if len(history) <= max_full_turns:
        return history
    cutoff = max(1, len(history) - keep_recent)
    compacted: list[dict[str, Any]] = []
    for idx, turn in enumerate(history):
        if idx == 0 or idx >= cutoff or turn.get("kind") != "assistant":
            compacted.append(turn)
            continue
        new_results = []
        for r in turn.get("results", []):
            name = r.get("name", "")
            status = r.get("status", {})
            if name in checkpoint_tools or not status.get("ok"):
                new_results.append(r)
            else:
                new_results.append({**r, "status": _summarize_tool_status(name, status)})
        reply = turn.get("reply")
        if reply is not None and hasattr(reply, "replay"):
            stripped_replay = _strip_reasoning_from_replay(reply.replay)
            if stripped_replay is not reply.replay:
                reply = replace(reply, replay=stripped_replay)
        compacted.append({**turn, "reply": reply, "results": new_results})
    return compacted

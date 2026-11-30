"""Working memory (TaskState) and history compaction for API2Action."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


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
            xyz = self.last_state.get("xyz_mm_rpy_deg")
            opening = self.last_state.get("opening_mm")
            if isinstance(xyz, list) and len(xyz) >= 3:
                coords = ",".join(f"{v:.1f}" for v in xyz[:3])
                parts.append(f"xyz_mm=[{coords}]")
            if isinstance(opening, (int, float)):
                parts.append(f"opening_mm={opening:.1f}")
            margin_warn = self.last_state.get("joint_margin_warn")
            if isinstance(margin_warn, str) and margin_warn:
                parts.append(f"margin_warn={margin_warn}")
        return "[TaskState] " + " | ".join(parts)


def _summarize_tool_status(name: str, status: dict[str, Any]) -> dict[str, Any]:
    if not status.get("ok") or status.get("skipped"):
        return status
    data = status.get("data")
    if not isinstance(data, dict) or not data:
        return status
    summary: dict[str, Any] = {"compacted": True}
    if "delta_xyz_mm_rpy_deg" in data:
        summary["delta_xyz_mm"] = data["delta_xyz_mm_rpy_deg"][:3]
    if "opening_mm" in data:
        summary["opening_mm"] = data["opening_mm"]
    if "grasped" in data:
        summary["grasped"] = data["grasped"]
    if "stalled" in data:
        summary["stalled"] = data["stalled"]
    after = data.get("after")
    if isinstance(after, dict) and "opening_mm" in after and "opening_mm" not in summary:
        summary["opening_mm"] = after["opening_mm"]
    return {"ok": True, "data": summary}


def compact_history(
    history: list[dict[str, Any]],
    *,
    checkpoint_tools: set[str] | frozenset[str] = frozenset(),
    max_full_turns: int = 14,
    keep_recent: int = 6,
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
        compacted.append({**turn, "results": new_results})
    return compacted

"""Pre-action guardrails and runtime stall detection for API2Action."""
from __future__ import annotations

import math
from typing import Any

from .base import ToolSpec


class ActionGuard:
    """Enforces checkpoint truncation, error truncation, and blind-action budgets."""

    def __init__(self, *, max_blind_actions: int = 2) -> None:
        self.max_blind_actions = max_blind_actions
        self.blind_actions = 0

    def on_observation(self, has_views: bool) -> None:
        if has_views:
            self.blind_actions = 0

    def check_before_call(
        self,
        tool: ToolSpec | None,
        *,
        steps: int,
        max_steps: int,
        batch_reason: str | None,
    ) -> tuple[dict[str, Any] | None, str | None, dict[str, Any] | None]:
        if batch_reason or steps >= max_steps:
            return (
                dict(ok=False, skipped=True, reason=batch_reason or "step limit"),
                batch_reason,
                None,
            )
        if tool is not None and tool.mutates_state and self.blind_actions >= self.max_blind_actions:
            reason = "visual check required"
            event = dict(
                kind="blind_budget_exceeded",
                blind_actions=self.blind_actions,
                blocked_tool=tool.name,
            )
            status = dict(
                ok=False,
                skipped=True,
                reason=reason,
                hint="Call capture_views to inspect the updated scene before issuing more motion commands.",
            )
            return status, reason, event
        return None, batch_reason, None

    def on_tool_executed(self, tool: ToolSpec | None, *, ok: bool, has_views: bool) -> str | None:
        if has_views:
            self.blind_actions = 0
        elif ok and tool is not None and tool.mutates_state:
            self.blind_actions += 1
        if not ok:
            return "truncated after error"
        if tool is not None and tool.checkpoint:
            return "truncated after " + tool.name
        return None


def _motion_magnitude(data: dict[str, Any]) -> tuple[float, float] | None:
    """Extract (position_delta_mm, opening_delta_mm) from a tool result payload if available."""
    pos_delta = None
    delta = data.get("delta_xyz_mm_rpy_deg")
    if isinstance(delta, list) and len(delta) >= 3:
        pos_delta = math.sqrt(sum(float(v) ** 2 for v in delta[:3]))
    before = data.get("before")
    after = data.get("after")
    if pos_delta is None and isinstance(before, dict) and isinstance(after, dict):
        b_xyz = before.get("xyz_mm_rpy_deg")
        a_xyz = after.get("xyz_mm_rpy_deg")
        if isinstance(b_xyz, list) and isinstance(a_xyz, list) and len(b_xyz) >= 3 and len(a_xyz) >= 3:
            pos_delta = math.sqrt(sum((float(a_xyz[i]) - float(b_xyz[i])) ** 2 for i in range(3)))
    grip_delta = None
    if isinstance(before, dict) and isinstance(after, dict):
        b_open = before.get("opening_mm")
        a_open = after.get("opening_mm")
        if isinstance(b_open, (int, float)) and isinstance(a_open, (int, float)):
            grip_delta = abs(float(a_open) - float(b_open))
    if pos_delta is None and grip_delta is None:
        return None
    return (0.0 if pos_delta is None else pos_delta, 0.0 if grip_delta is None else grip_delta)


class StallDetector:
    """Detects consecutive tool failures or repeated no-progress physical actions."""

    def __init__(
        self,
        *,
        max_consecutive_errors: int = 3,
        no_progress_window: int = 4,
        min_pos_delta_mm: float = 5.0,
        min_opening_delta_mm: float = 1.5,
    ) -> None:
        self.max_consecutive_errors = max_consecutive_errors
        self.no_progress_window = no_progress_window
        self.min_pos_delta_mm = min_pos_delta_mm
        self.min_opening_delta_mm = min_opening_delta_mm
        self.consecutive_errors = 0
        self.recent_motions: list[tuple[float, float]] = []

    def reset(self) -> None:
        self.consecutive_errors = 0
        self.recent_motions.clear()

    def on_tool_result(self, tool: ToolSpec | None, status: dict[str, Any], *, has_views: bool) -> dict[str, Any] | None:
        if status.get("skipped"):
            return None
        if not status.get("ok"):
            self.consecutive_errors += 1
            if self.consecutive_errors >= self.max_consecutive_errors:
                count = self.consecutive_errors
                self.consecutive_errors = 0
                return dict(
                    kind="consecutive_errors",
                    count=count,
                    message=(
                        f"[Harness Notice] {count} consecutive tool failures occurred. "
                        "Call capture_views and state() to reassess the scene, change strategy, "
                        "or stop and report the exact blocker to the user."
                    ),
                )
            return None

        self.consecutive_errors = 0
        if has_views and (tool is None or not tool.mutates_state):
            self.recent_motions.clear()
            return None
        if tool is not None and tool.mutates_state:
            data = status.get("data")
            if isinstance(data, dict):
                if data.get("stalled") is True:
                    self.recent_motions.clear()
                    return None
                mag = _motion_magnitude(data)
                if mag is not None:
                    self.recent_motions.append(mag)
                    if len(self.recent_motions) > self.no_progress_window:
                        self.recent_motions.pop(0)
                    if len(self.recent_motions) == self.no_progress_window and all(
                        p < self.min_pos_delta_mm and g < self.min_opening_delta_mm
                        for p, g in self.recent_motions
                    ):
                        self.recent_motions.clear()
                        return dict(
                            kind="no_progress_stall",
                            window=self.no_progress_window,
                            message=(
                                f"[Harness Notice] Last {self.no_progress_window} physical actions produced "
                                f"minimal displacement (<{self.min_pos_delta_mm:.0f} mm) and opening change "
                                f"(<{self.min_opening_delta_mm:.1f} mm). Call capture_views to check whether "
                                "the arm is stuck or misaligned, switch strategy, or report the blocker."
                            ),
                        )
        return None

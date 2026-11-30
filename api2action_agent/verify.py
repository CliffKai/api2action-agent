"""Finish gate and optional independent visual verifier for API2Action."""
from __future__ import annotations

import json
import re
from typing import Any

from .base import EnvSpec

VERIFIER_SYSTEM_PROMPT = (
    "You are an independent, skeptical QA verifier for a robot task.\n"
    "You receive ONLY the original user instruction, the final camera images, and the final robot state.\n"
    "Judge strictly from visual and sensor evidence whether the user's goal is actually satisfied.\n"
    "Do NOT give the benefit of the doubt if the target is missing, dropped, misaligned, or obscured.\n"
    'Respond with ONLY a JSON object: {"verdict": "pass" | "fail" | "uncertain", '
    '"evidence": "brief objective observation", "next_hint": "concrete correction if fail, else empty string"}.'
)


def parse_verdict(text: str) -> dict[str, str]:
    raw = (text or "").strip()
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            verdict = str(obj.get("verdict", "")).strip().lower()
            if verdict in ("pass", "fail", "uncertain"):
                return {
                    "verdict": verdict,
                    "evidence": str(obj.get("evidence", "")).strip(),
                    "next_hint": str(obj.get("next_hint", "")).strip(),
                }
        except json.JSONDecodeError:
            pass
    return {
        "verdict": "uncertain",
        "evidence": raw[:200],
        "next_hint": "",
    }


class FinishGate:
    """Two-level completion gate: Level 1 fresh-view check + Level 2 optional independent verifier."""

    def __init__(self, *, verify_enabled: bool = False, max_level1_rejects: int = 2, max_level2_rejects: int = 2) -> None:
        self.verify_enabled = verify_enabled
        self.max_level1_rejects = max_level1_rejects
        self.max_level2_rejects = max_level2_rejects
        self.level1_rejects = 0
        self.level2_rejects = 0

    def reset(self) -> None:
        self.level1_rejects = 0
        self.level2_rejects = 0

    def check(
        self,
        *,
        instruction: str,
        blind_actions: int,
        last_state: dict[str, Any],
        last_obs: dict[str, Any] | None,
        images: dict[int, Any],
        model: Any,
    ) -> tuple[bool, dict[str, Any] | None, str | None]:
        # Level 1: deterministic fresh-view requirement after mutating actions.
        if blind_actions > 0 and self.level1_rejects < self.max_level1_rejects:
            self.level1_rejects += 1
            event = dict(kind="finish_gate_no_fresh_view", blind_actions=blind_actions)
            feedback = (
                "[Harness Finish Gate] You performed physical action(s) without inspecting "
                "fresh camera views afterward. Call capture_views to visually verify the "
                "final scene before claiming completion."
            )
            return False, event, feedback

        # Level 2: optional independent visual verifier (no execution history bias).
        if self.verify_enabled and last_obs is not None and self.level2_rejects < self.max_level2_rejects:
            verify_spec = EnvSpec(VERIFIER_SYSTEM_PROMPT, [])
            verify_history = [
                dict(
                    kind="user",
                    text=f"Original user instruction: {instruction}\nVerify whether the final scene satisfies this instruction.",
                    state=last_state or {},
                    obs=last_obs,
                )
            ]
            try:
                reply = model.respond(
                    verify_spec,
                    verify_history,
                    images,
                    system_prompt=VERIFIER_SYSTEM_PROMPT,
                    tools=[],
                )
            except TypeError:
                reply = model.respond(verify_spec, verify_history, images)
            parsed = parse_verdict(reply.text)
            event = dict(kind="verifier", **parsed)
            if reply.usage:
                event["usage"] = reply.usage
            if parsed["verdict"] == "fail":
                self.level2_rejects += 1
                feedback = (
                    f"[Harness Verifier FAIL] Independent visual check found the task is not complete: "
                    f"{parsed['evidence']}. Next step: {parsed['next_hint'] or 'Inspect views and correct before finishing.'}"
                )
                return False, event, feedback
            return True, event, None

        return True, None, None
